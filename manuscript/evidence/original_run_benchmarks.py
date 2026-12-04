"""Reproducible post-review validation benchmarks for low_rank (commit e02a347+).

Runs two self-contained studies:
  1. Real-data downstream predictive evaluation (6 MoleculeNet datasets x 5 seeds x 2 models):
     Random, Bemis-Murcko Scaffold, Low-Rank Plain, Low-Rank Stratified, and Low-Rank Combined (p=3 + RLS).
  2. Powered-kernel (p=3, rank 256) landmark comparison (uniform, kmeans++, kmeans||, importance-reweighted rls)
     across all 6 MoleculeNet datasets x 3 seeds, plus exact-count boundary-pool swap polish speedup.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from xgboost import XGBClassifier, XGBRegressor

from lowrank import SplitSpec, nystrom_features, split
from lowrank.diagnostics import factor_pair_error, prepare_reference
from lowrank.datasets.sources import load_dataset
from lowrank.factors import FactorOps
from lowrank.optimize import _batched_swap_polish, swap_polish
from lowrank.splitters.common.leakage_metrics import scaled_lpi

OUT_DIR = Path(__file__).resolve().parent
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def load_moleculenet(name: str):
    ds = load_dataset(name)
    if not ds.available:
        raise RuntimeError(f"Dataset {name} unavailable: {ds.reason}")
    ids = list(ds.feature_data)
    smiles, fps, ys = [], [], []
    for eid in ids:
        tgt = ds.targets.get(eid) if ds.targets else None
        if tgt is None:
            continue
        val = float(tgt)
        if not np.isfinite(val):
            continue
        smiles.append(str(ds.smiles[eid]) if ds.smiles and eid in ds.smiles else "")
        fps.append(np.asarray(ds.feature_data[eid], dtype=np.float32))
        ys.append(val)
    return smiles, np.asarray(fps, dtype=np.float32), np.asarray(ys, dtype=np.float64)


def exact_nnl_tanimoto(X: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray) -> float:
    Xtr = X[tr_idx]
    Xte = X[te_idx]
    card_tr = Xtr.sum(axis=1)
    card_te = Xte.sum(axis=1)
    inter = Xte @ Xtr.T
    union = card_te[:, None] + card_tr[None, :] - inter
    sim = np.where(union > 0, inter / union, 0.0)
    return float(sim.max(axis=1).mean())


def scaffold_split(smiles: list[str], splits=(8, 1, 1), seed: int = 0) -> np.ndarray:
    n = len(smiles)
    total = sum(splits)
    targets = [int(round(n * s / total)) for s in splits]
    targets[0] += n - sum(targets)
    groups = defaultdict(list)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol is not None else ""
        groups[scaf].append(i)
    rng = np.random.default_rng(seed)
    group_list = list(groups.values())
    # Deterministic tie-break by seed, largest groups first (standard DeepChem/MoleculeNet)
    order = rng.permutation(len(group_list))
    group_list = [group_list[i] for i in order]
    group_list.sort(key=len, reverse=True)
    labels = np.empty(n, dtype=np.int64)
    counts = [0, 0, 0]
    for grp in group_list:
        # Place into first fold with room, else fold with largest remaining capacity
        placed = False
        for c in range(3):
            if counts[c] + len(grp) <= targets[c]:
                labels[grp] = c
                counts[c] += len(grp)
                placed = True
                break
        if not placed:
            c = int(np.argmax([targets[j] - counts[j] for j in range(3)]))
            labels[grp] = c
            counts[c] += len(grp)
    return labels


def make_strata(y: np.ndarray, task: str) -> dict[int, int]:
    if task == "classification":
        return {i: int(round(y[i])) for i in range(len(y))}
    # 5-quantile strata for regression
    qs = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(y, qs)
    return {i: int(bins[i]) for i in range(len(y))}


def eval_models(X: np.ndarray, y: np.ndarray, task: str, tr: np.ndarray, te: np.ndarray, seed: int):
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te], y[te]
    if task == "classification":
        ytr_i, yte_i = ytr.astype(int), yte.astype(int)
        shift = float(abs(yte_i.mean() - ytr_i.mean()))
        if len(np.unique(ytr_i)) < 2 or len(np.unique(yte_i)) < 2:
            return dict(shift=shift, rf=float("nan"), xgb=float("nan"))
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=8).fit(Xtr, ytr_i)
        rf_auc = float(roc_auc_score(yte_i, rf.predict_proba(Xte)[:, 1]))
        xgb = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=8,
        ).fit(Xtr, ytr_i)
        xgb_auc = float(roc_auc_score(yte_i, xgb.predict_proba(Xte)[:, 1]))
        return dict(shift=shift, rf=rf_auc, xgb=xgb_auc)
    else:
        sd_all = float(np.std(y)) + 1e-12
        shift = float(abs(yte.mean() - ytr.mean()) / sd_all)
        rf = RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=8).fit(Xtr, ytr)
        rf_rmse = float(np.sqrt(mean_squared_error(yte, rf.predict(Xte))))
        xgb = XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=8,
        ).fit(Xtr, ytr)
        xgb_rmse = float(np.sqrt(mean_squared_error(yte, xgb.predict(Xte))))
        return dict(shift=shift, rf=rf_rmse, xgb=xgb_rmse)


def run_predictive_study():
    datasets = [
        ("freesolv", "moleculenet_freesolv", "regression"),
        ("esol", "moleculenet_esol", "regression"),
        ("lipophilicity", "moleculenet_lipophilicity", "regression"),
        ("bace", "moleculenet_bace", "classification"),
        ("bbbp", "moleculenet_bbbp", "classification"),
        ("tox21", "moleculenet_tox21", "classification"),
    ]
    seeds = [0, 1, 2, 3, 4]
    records = []
    for short, key, task in datasets:
        smiles, X, y = load_moleculenet(key)
        n = len(X)
        data = dict(enumerate(X))
        strata = make_strata(y, task)
        print(f"\n=== Predictive study: {short} ({task}, n={n}) ===", flush=True)
        for seed in seeds:
            spec = SplitSpec([8, 1, 1], ["train", "val", "test"], seed=seed)
            rng = np.random.default_rng(seed)
            t0 = [int(round(n * 0.8)), int(round(n * 0.1))]
            t0.append(n - sum(t0))
            lab_rand = np.concatenate([np.full(t0[c], c, dtype=np.int64) for c in range(3)])
            rng.shuffle(lab_rand)

            lab_scaf = scaffold_split(smiles, (8, 1, 1), seed=seed)

            r_plain = split("lowrank", data, spec, rank=256, device="cpu", leakage_diagnostic="none")
            lab_plain = np.array([{"train": 0, "val": 1, "test": 2}[r_plain.assignment[i]] for i in range(n)])

            r_strat = split("lowrank", data, spec, rank=256, strata=strata, device="cpu", leakage_diagnostic="none")
            lab_strat = np.array([{"train": 0, "val": 1, "test": 2}[r_strat.assignment[i]] for i in range(n)])

            r_comb = split(
                "lowrank", data, spec, rank=256, kernel_power=3, landmark="rls",
                must_link=0.4, device="cpu", leakage_diagnostic="none",
            )
            lab_comb = np.array([{"train": 0, "val": 1, "test": 2}[r_comb.assignment[i]] for i in range(n)])

            for method, lab in (
                ("random", lab_rand),
                ("scaffold", lab_scaf),
                ("lowrank_plain", lab_plain),
                ("lowrank_stratified", lab_strat),
                ("lowrank_combined_rls", lab_comb),
            ):
                tr = np.flatnonzero(lab == 0)
                te = np.flatnonzero(lab == 2)
                g_leak = float(scaled_lpi(X, lab, metric="tanimoto"))
                nnl = exact_nnl_tanimoto(X, tr, te)
                ev = eval_models(X, y, task, tr, te, seed=seed)
                records.append(dict(
                    dataset=short, task=task, n=n, seed=seed, method=method,
                    global_leak=g_leak, nnl=nnl, **ev,
                ))
        # Print dataset summary
        for method in ("random", "scaffold", "lowrank_plain", "lowrank_stratified", "lowrank_combined_rls"):
            sub = [r for r in records if r["dataset"] == short and r["method"] == method]
            print(
                f"  {method:20s} leak={np.mean([r['global_leak'] for r in sub]):.3f} "
                f"nnl={np.mean([r['nnl'] for r in sub]):.3f} "
                f"shift={np.mean([r['shift'] for r in sub]):.3f} "
                f"rf={np.nanmean([r['rf'] for r in sub]):.3f}±{np.nanstd([r['rf'] for r in sub]):.3f} "
                f"xgb={np.nanmean([r['xgb'] for r in sub]):.3f}±{np.nanstd([r['xgb'] for r in sub]):.3f}",
                flush=True,
            )
    return records


def run_rls_p3_study():
    datasets = [
        ("freesolv", "moleculenet_freesolv"),
        ("esol", "moleculenet_esol"),
        ("bace", "moleculenet_bace"),
        ("bbbp", "moleculenet_bbbp"),
        ("lipophilicity", "moleculenet_lipophilicity"),
        ("tox21", "moleculenet_tox21"),
    ]
    seeds = [0, 1, 2]
    records = []
    print("\n=== Powered-kernel (p=3, rank=256) Landmark Study ===", flush=True)
    for short, key in datasets:
        _, X, _ = load_moleculenet(key)
        n = len(X)
        data = dict(enumerate(X))
        ref = prepare_reference(X, "tanimoto", "cpu")
        for seed in seeds:
            spec = SplitSpec([8, 1, 1], ["train", "val", "test"], seed=seed)
            for lm in ("uniform", "kmeans++", "kmeans||", "rls"):
                t0 = time.perf_counter()
                res = split(
                    "lowrank", data, spec, rank=256, kernel_power=3, landmark=lm,
                    device="cpu", leakage_diagnostic="none",
                )
                elapsed = time.perf_counter() - t0
                lab = np.array([{"train": 0, "val": 1, "test": 2}[res.assignment[i]] for i in range(n)])
                B, _ = nystrom_features(
                    X, rank=256, metric="tanimoto", landmark=lm, kernel_power=3, seed=seed, device="cpu"
                )
                err = factor_pair_error(B, ref, "tanimoto", pairs=16384, seed=100 + seed, kernel_power=3, labels=lab)
                g_leak = float(scaled_lpi(X, lab, metric="tanimoto"))
                records.append(dict(
                    dataset=short, n=n, seed=seed, landmark=lm,
                    cut_rel=float(err["cut_relative_error"]["estimate"]),
                    pair_mae=float(err["relative_pair_mae"]["estimate"]),
                    global_leak=g_leak, seconds=elapsed,
                ))
        for lm in ("uniform", "kmeans++", "kmeans||", "rls"):
            sub = [r for r in records if r["dataset"] == short and r["landmark"] == lm]
            print(
                f"  {short:14s} {lm:9s} cut_rel={100*np.mean([r['cut_rel'] for r in sub]):5.2f}%±{100*np.std([r['cut_rel'] for r in sub]):4.2f}% "
                f"pair_mae={np.mean([r['pair_mae'] for r in sub]):.4f} leak={np.mean([r['global_leak'] for r in sub]):.3f}",
                flush=True,
            )
    return records


def run_swap_speedup_study():
    print("\n=== Exact-Count Swap Polish Speedup (unbatched vs boundary-pool) ===", flush=True)
    records = []
    for n in (2000, 8000, 20000):
        rng = np.random.default_rng(42)
        B = rng.normal(size=(n, 256)).astype(np.float32)
        B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-8
        ops = FactorOps(B, device="cpu")
        self_sim = ops.diagonal()
        k = 3
        sizes = [int(round(n * 0.8)), int(round(n * 0.1))]
        sizes.append(n - sum(sizes))
        init_np = np.concatenate([np.full(sizes[c], c, dtype=np.int64) for c in range(k)])
        rng.shuffle(init_np)
        max_swaps = 50

        lab1 = ops.labels(init_np, k)
        S1 = ops.mass(lab1, k)
        t0 = time.perf_counter()
        lab1, sw1 = swap_polish(
            ops.column, lab1, S1, self_sim, k, max_swaps=max_swaps, sim_block=ops.block
        )
        t_unbatched = time.perf_counter() - t0
        c1 = ops.cost(lab1, k)

        lab2 = ops.labels(init_np, k)
        t0 = time.perf_counter()
        lab2, sw2 = _batched_swap_polish(ops, lab2, self_sim, k, max_swaps=max_swaps)
        t_batched = time.perf_counter() - t0
        c2 = ops.cost(lab2, k)

        records.append(dict(
            n=n, max_swaps=max_swaps,
            unbatched_s=t_unbatched, unbatched_swaps=int(sw1), unbatched_cost=c1,
            batched_s=t_batched, batched_swaps=int(sw2), batched_cost=c2,
            speedup=t_unbatched / max(t_batched, 1e-9),
        ))
        print(
            f"  n={n:6d}: unbatched={t_unbatched:.3f}s ({sw1} sw) vs batched={t_batched:.3f}s ({sw2} sw) -> {t_unbatched/max(t_batched,1e-9):.1f}x",
            flush=True,
        )
    return records


if __name__ == "__main__":
    pred = run_predictive_study()
    rls = run_rls_p3_study()
    swap = run_swap_speedup_study()
    out = dict(predictive=pred, rls_p3=rls, swap_speedup=swap)
    out_path = OUT_DIR / "post_review_validation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)
