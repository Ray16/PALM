"""Regression tests for correctness, statistical, and efficiency fixes from critical review."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from lowrank import SplitSpec, balanced_lloyd, fm_polish, nystrom_features, split
from lowrank.diagnostics import _cut_acceptance
from lowrank.factors import FactorOps
from lowrank.grouped import grouped_split, interpolate_groups_to_random, must_link_groups
from lowrank.local import SparseTerm, normalize_components
from lowrank.nystrom import _LandmarkSampler
from lowrank.optimize import _centered_spectral_basis, _weighted_polish, interpolate_to_random
from lowrank.splitters.common.balanced_assignment import capacity_corridor
from lowrank.splitters.common.pairwise_similarity import normalize_cosine


def test_cut_acceptance_never_accepts_uncalibrated_insufficient_mass():
    """When sampled ci95 is None (insufficient_mass), rel_est <= rel_tol must NOT accept."""
    cut_rel = {
        "estimate": 0.01,  # below rel_tol=0.1, but uncalibrated!
        "ci95": None,
        "exact": False,
        "status": "insufficient_mass",
    }
    res = _cut_acceptance(
        cut_rel, abs_upper=0.02, cut_mass=1e-4, rel_tol=0.1, abs_floor=1e-3
    )
    assert res["accepted"] is False
    assert res["status"] == "unresolved_low_cut_mass"
    assert res["cut_relative_upper"] is None

    # Below abs_floor may still accept as accepted_below_abs_floor
    res_floor = _cut_acceptance(
        cut_rel, abs_upper=5e-4, cut_mass=1e-4, rel_tol=0.1, abs_floor=1e-3
    )
    assert res_floor["accepted"] is True
    assert res_floor["status"] == "accepted_below_abs_floor"


def test_rls_importance_reweighting_and_power_landmarks_flag():
    """Importance-reweighted RLS downweights duplicate clusters vs outliers and honors power_landmarks=False."""
    import torch

    rng = np.random.default_rng(7)
    # 200 identical cluster points + 20 distinct orthogonal-ish outliers
    cluster = np.zeros((200, 64), dtype=np.float32)
    cluster[:, :8] = 1.0
    outliers = np.zeros((20, 64), dtype=np.float32)
    for i in range(20):
        outliers[i, 8 + (i * 2) % 52 : 8 + (i * 2) % 52 + 4] = 1.0
    X = np.vstack([cluster, outliers])
    Xt = torch.as_tensor(X, dtype=torch.float32)

    # Explicit power_landmarks=False must be respected
    s_false = _LandmarkSampler(Xt, "tanimoto", seed=0, method="rls", kernel_power=3, power_landmarks=False)
    assert s_false.power_landmarks is False
    s_default = _LandmarkSampler(Xt, "tanimoto", seed=0, method="rls", kernel_power=3, power_landmarks=None)
    assert s_default.power_landmarks is True

    # Seed sampler with 10 cluster landmarks and check RLS weights:
    # outliers should receive dramatically higher weight than remaining cluster duplicates.
    s = _LandmarkSampler(Xt, "tanimoto", seed=0, method="rls", kernel_power=1)
    for idx in range(10):
        s.chosen.append(idx)
        s.chosen_probs.append(10.0 / len(X))
        s.selected[idx] = True
    w = s._rls_weights(target_rank=24).numpy()
    mean_cluster_w = float(w[10:200].mean())
    mean_outlier_w = float(w[200:].mean())
    assert mean_outlier_w > 5.0 * mean_cluster_w


def test_centroid_linkage_uses_mean_cross_similarity_and_kernel_power():
    """Centroid linkage compares mean cross-cluster factor similarity against tau**kernel_power."""
    # Two clusters of 2 points each with internal similarity 0.8 and cross similarity 0.50.
    # Normalized cosine of centroids would be 0.50 / 0.90 = 0.556 (> 0.52),
    # whereas exact mean cross similarity is 0.50 (< 0.52).
    B = np.array(
        [
            [0.8, 0.4, 0.0],
            [0.8, 0.4, 0.0],
            [0.4, 0.45, 0.7],
            [0.4, 0.45, 0.7],
        ],
        dtype=np.float64,
    )
    # Cross dot = 0.8*0.4 + 0.4*0.45 = 0.32 + 0.18 = 0.50; within dot = 0.8^2 + 0.4^2 = 0.80
    # Supply explicit nbrs with intra-cluster sim=0.95, inter-cluster sim=0.55 >= tau=0.52
    idx = np.array([[1, 2], [0, 3], [3, 0], [2, 1]], dtype=np.int64)
    sim = np.array([[0.95, 0.55], [0.95, 0.55], [0.95, 0.55], [0.95, 0.55]], dtype=np.float32)
    gid = must_link_groups(
        np.ones((4, 2)), "cosine", tau=0.52, max_group=4, k=2, nbrs=(idx, sim), B=B, linkage="centroid"
    )
    # Must NOT merge the two clusters since mean cross similarity 0.50 < 0.52
    assert len(np.unique(gid)) == 2
    assert gid[0] == gid[1] and gid[2] == gid[3] and gid[0] != gid[2]


def test_interpolate_groups_to_random_moves_heterogeneous_groups_at_exact_counts():
    """At epsilon=0.0, alpha=0.0, heterogeneous groups must still randomize while staying intact."""
    # Group sizes: [5, 4, 3, 2, 1, 5, 4, 3, 2, 1] -> total 30, 50/50 split (15, 15)
    sizes = [5, 4, 3, 2, 1, 5, 4, 3, 2, 1]
    gid = np.concatenate([np.full(s, g, dtype=np.int64) for g, s in enumerate(sizes)])
    labels = np.concatenate([np.zeros(15, dtype=np.int64), np.ones(15, dtype=np.int64)])
    moved_any = False
    for seed in range(5):
        out = interpolate_groups_to_random(labels, gid, alpha=0.0, splits=[1, 1], epsilon=0.0, seed=seed)
        assert np.bincount(out, minlength=2).tolist() == [15, 15]
        # Every group remains intact
        for g in range(len(sizes)):
            assert len(np.unique(out[gid == g])) == 1
        if not np.array_equal(out, labels):
            moved_any = True
    assert moved_any


def test_local_term_supports_sparse_B_and_fold_weights():
    """normalize_components works on CSR sparse B, and local penalty honors fold_weights."""
    rng = np.random.default_rng(12)
    n = 30
    B_sp = sparse.random(n, 8, density=0.4, format="csr", random_state=12, dtype=np.float32)
    R = rng.random((n, n))
    R[R < 0.85] = 0.0
    R = sparse.csr_matrix(R + R.T)
    R.setdiag(0.0)
    R.eliminate_zeros()

    scaled_B, penalty, info = normalize_components(B_sp, R, 0.5)
    assert sparse.issparse(scaled_B)
    assert info["global_factor_mass"] > 0

    # Weighted fold_weights with W[1, 2] = 0 (ignore val-test leakage)
    W = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    term = SparseTerm(R)
    lab = np.array([0] * 10 + [1] * 10 + [2] * 10)
    R_dense = R.toarray()
    expected = 0.5 * float(np.sum(R_dense * W[lab[:, None], lab[None, :]]))
    assert term.cross(lab, fold_weights=W) == pytest.approx(expected, rel=1e-6)

    # Monotonicity of balanced_lloyd + fm_polish + grouped_split with local + fold_weights
    B_dense = rng.random((n, 6)).astype(np.float32)
    S_tot = B_dense @ B_dense.T + R_dense

    def total_weighted_cut(z):
        return 0.5 * float(np.sum(S_tot * W[z[:, None], z[None, :]]))

    init = np.array([0] * 10 + [1] * 10 + [2] * 10)
    lab_lloyd = balanced_lloyd(B_dense, [1, 1, 1], init_labels=init, fold_weights=W, local=R)
    assert total_weighted_cut(lab_lloyd) <= total_weighted_cut(init) + 1e-5
    lab_fm, _ = fm_polish(B_dense, lab_lloyd, [1, 1, 1], epsilon=0.1, fold_weights=W, local=R)
    assert total_weighted_cut(lab_fm) <= total_weighted_cut(lab_lloyd) + 1e-5

    gid = np.repeat(np.arange(15), 2)
    lab_grp, _ = grouped_split(
        B_dense, gid, [1, 1, 1], epsilon=0.1, n_restarts=2, seed=0, fold_weights=W, local=R
    )
    assert len(lab_grp) == n


def test_strata_preserved_under_hardness_and_global_corridor():
    """strata + hardness preserves per-stratum counts, and strata + balance_slack respects global corridor."""
    rng = np.random.default_rng(21)
    n = 120
    X = rng.normal(size=(n, 8)).astype(np.float32)
    # 12 small strata of size 10 each
    strata = np.repeat(np.arange(12), 10)
    data = {i: X[i] for i in range(n)}
    spec = SplitSpec([8, 1, 1], ["train", "val", "test"], seed=3)

    res = split(
        "lowrank",
        data,
        spec,
        rank=8,
        strata={i: int(strata[i]) for i in range(n)},
        hardness=0.4,
        leakage_diagnostic="none",
    )
    labels = np.array([{"train": 0, "val": 1, "test": 2}[res.assignment[i]] for i in range(n)])
    for s in range(12):
        assert np.bincount(labels[strata == s], minlength=3).tolist() == [8, 1, 1]

    # With balance_slack > 0 across 12 small strata, realized global counts must stay in global corridor
    res_slack = split(
        "lowrank",
        data,
        spec,
        rank=8,
        strata={i: int(strata[i]) for i in range(n)},
        balance_slack=0.1,
        leakage_diagnostic="none",
    )
    counts = np.array([res_slack.diagnostics["split_counts"][nm] for nm in ("train", "val", "test")])
    caps, floors = capacity_corridor(n, [8, 1, 1], 0.1)
    assert np.all(counts >= floors) and np.all(counts <= caps)


def test_weighted_polish_swap_symmetry():
    """_weighted_polish must find improving swaps whose top-gain endpoint sits in fold b > a."""
    import torch

    # 10 points in fold 0 (9 identical + 1 misassigned), 10 points in fold 1 (9 identical + 1 misassigned)
    # Make fold 1 have 9 decoy points + 1 clear swap partner so asymmetric search from fold 0 could miss it
    B = np.zeros((20, 2), dtype=np.float32)
    B[:9, 0] = 1.0
    B[9, 1] = 1.0  # misassigned in fold 0
    B[10:19, 1] = 1.0
    B[19, 0] = 1.0  # misassigned in fold 1
    lab = np.array([0] * 10 + [1] * 10, dtype=np.int64)
    W = np.array([[0.0, 2.0], [2.0, 0.0]])
    ops = FactorOps(B, device="cpu")
    M = ops.mass(ops.labels(lab, 2), 2)
    R = torch.zeros_like(M)
    out_lab, moves = _weighted_polish(
        ops,
        ops.labels(lab, 2),
        M,
        R,
        ops.diagonal(),
        W,
        np.array([10, 10]),
        np.array([10, 10]),
        None,
        1e-6,
        20,
    )
    assert moves >= 1
    assert ops.cost(out_lab, 2, W) < 1e-6


def test_sparse_spectral_basis_high_r_uses_svds():
    """_centered_spectral_basis handles sparse factors with r > 512 without densifying (r, r)."""
    B = sparse.random(120, 600, density=0.05, format="csr", random_state=5, dtype=np.float32)
    ops = FactorOps(B)
    basis = _centered_spectral_basis(ops, k=3)
    assert basis.shape == (120, 6)
    assert np.isfinite(basis.numpy()).all()


def test_batched_sums_precise_matches_sums_precise():
    """FactorOps.batched_sums(precise=True) accumulates in float64 without float32 sum absorption."""
    rng = np.random.default_rng(99)
    n = 5000
    # Large positive + negative offset that would suffer float32 cancellation inside a 4096 block
    B = np.full((n, 4), 1e4, dtype=np.float32)
    B[::2] = -1e4
    B += rng.uniform(-0.1, 0.1, size=(n, 4)).astype(np.float32)
    ops = FactorOps(B, device="cpu")
    lab1 = ops.labels(rng.integers(0, 3, size=n), 3)
    lab2 = ops.labels(rng.integers(0, 3, size=n), 3)
    p_batched = ops.batched_sums([lab1, lab2], 3, precise=True)
    p_single1 = ops.sums(lab1, 3, precise=True)
    p_single2 = ops.sums(lab2, 3, precise=True)
    assert np.allclose(p_batched[0].numpy(), p_single1.numpy(), atol=1e-7, rtol=1e-10)
    assert np.allclose(p_batched[1].numpy(), p_single2.numpy(), atol=1e-7, rtol=1e-10)


def test_chunked_normalize_cosine_matches_exact():
    """Chunked normalize_cosine matches unchunked float64 normalization."""
    import torch

    rng = np.random.default_rng(3)
    X = torch.as_tensor(rng.normal(scale=1e20, size=(50, 16)), dtype=torch.float32)
    ref = normalize_cosine(X, block_size=100)
    chunked = normalize_cosine(X, block_size=13)
    assert torch.allclose(ref, chunked, atol=1e-6)


def test_api_parity_device_linearization_and_timings():
    """LowRankSplitter exposes device, linearization, and local_graph_s; LowRankNDSplitter exposes leakage_diagnostic."""
    rng = np.random.default_rng(4)
    X = (rng.random((60, 32)) < 0.2).astype(np.float32)
    res = split(
        "lowrank",
        dict(enumerate(X)),
        SplitSpec([8, 1, 1], ["train", "val", "test"], seed=0),
        rank=12,
        device="cpu",
        linearization="full",
        local_weight=0.2,
        local_threshold=0.2,
        leakage_diagnostic="none",
    )
    assert "local_graph_s" in res.diagnostics["timings"]
    assert res.diagnostics["optimization"]["linearization"] == "full"

    records = [{"a": i % 10, "b": i % 7} for i in range(40)]
    afm = {"a": {k: rng.normal(size=4).astype(np.float32) for k in range(10)}, "b": {}}
    res_nd = split(
        "lowrank_nd",
        (records, afm),
        SplitSpec([8, 2], ["train", "test"], seed=0),
        rank=6,
        device="cpu",
        linearization="full",
        leakage_diagnostic="none",
    )
    assert res_nd.diagnostics["leakage"] is None
    assert res_nd.diagnostics["optimization"]["linearization"] == "full"


def test_deduplicated_axis_features_matches_full_record_weighted_standardization():
    """_deduplicated_axis_features matches prepare_reference(F[has], 'euclidean') without (n, d) alloc."""
    from lowrank.diagnostics import prepare_reference
    from lowrank.nd import _deduplicated_axis_features
    from lowrank.splitters.common.leakage_metrics import axis_features

    rng = np.random.default_rng(17)
    # 5 unique entities with skewed multiplicities across 100 records + 10 missing
    fmap = {f"e{i}": rng.normal(loc=i * 2.0, scale=1.5, size=12).astype(np.float32) for i in range(5)}
    keys = [f"e{0}"] * 40 + [f"e{1}"] * 25 + [f"e{2}"] * 15 + [f"e{3}"] * 10 + [f"e{4}"] * 10 + [f"m{j}" for j in range(10)]
    records = [{"a": k} for k in keys]

    vals_ref, F_ref, has_ref, metric_ref = axis_features(records, fmap, "a", "euclidean")
    prep_ref = prepare_reference(F_ref[has_ref], "euclidean").numpy()

    vals_u, has_u, uniq_u, inv_u, metric_u = _deduplicated_axis_features(records, fmap, "a", "euclidean")
    assert vals_u == vals_ref
    assert np.array_equal(has_u, has_ref)
    assert metric_u == metric_ref == "euclidean"
    reconstructed = uniq_u[inv_u]
    assert np.allclose(reconstructed, prep_ref, atol=1e-5, rtol=1e-5)
