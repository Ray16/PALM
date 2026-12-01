"""Target-gap API: request a difficulty through an empirical calibration.

The ``hardness`` dial ``alpha in [0,1]`` randomizes a partition at fixed counts.
Its relationship to a model's generalization gap is dataset- and model-specific;
it is not a pointwise guarantee and can fail to transfer to another model. This
module fits and inverts that empirical relationship:

    calibrate_gap(...)  → GapCalibrator (isotonic piecewise fit; optional linear summary)
    calibrator.invert(target_gap)  → the alpha whose predicted gap is closest
    split_for_gap(..., target_gap=...)  → the actual split at that alpha

This public API measures train-minus-test score gaps. The manuscript
also studies a separately defined random-relative test difficulty,
using the generic GapCalibrator to interpolate those observations.
These definitions must not be interchanged.

The train-minus-test gap is measured with the same estimator as
``experiments/hardness_control.py`` (``eval.model_eval.evaluate_gap``), so
calibrations are directly comparable.

The calibration slope ``a`` is dataset-specific, so calibrate per
(dataset, features, model). A calibrator is cheap to reuse across many target
requests once fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# NOTE: `splitters` and `eval.model_eval` are imported lazily
# inside the functions below. This module is re-exported from `lowrank.__init__`,
# which the splitter registry imports — a module-level `import splitters` here
# would be circular (splitters -> lowrank -> target_gap -> splitters), and pulling in
# the benchmarks model stack on every registry import is needless coupling.

DEFAULT_PROBE_ALPHAS: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_SEEDS: Tuple[int, ...] = (0, 1, 2)


# --------------------------------------------------------------------------- #
# gap measurement (shared with experiments/hardness_control.py)
# --------------------------------------------------------------------------- #
def measure_gap(feature_data: Dict, X: np.ndarray, y: np.ndarray, task_type: str,
                alpha: float, seeds: Sequence[int] = DEFAULT_SEEDS,
                splits: Sequence[float] = (8, 2),
                names: Sequence[str] = ("train", "test")) -> Dict[str, float]:
    """Mean realized generalization gap of a ``hardness=alpha`` split over ``seeds``.

    Produces a low-rank split at the given hardness for each seed, fits/scores the
    benchmark model on it (``evaluate_gap``), and averages. ``ids`` order of
    ``feature_data`` must match the rows of ``X``/``y`` (as in hardness_control.py).
    Returns ``{"alpha", "gap_mean", "gap_std", "leakage_mean", "n_ok"}``.
    """
    from lowrank.splitters import SplitSpec, split
    from lowrank.eval.model_eval import evaluate_gap

    ids = list(feature_data)
    train_name = "train" if "train" in names else names[0]
    test_name = "test" if "test" in names else names[-1]
    gaps: List[float] = []
    leaks: List[float] = []
    for seed in seeds:
        res = split("lowrank", feature_data,
                    SplitSpec(list(splits), list(names), seed=seed), hardness=alpha)
        tr = [j for j, i in enumerate(ids) if res.assignment[i] == train_name]
        te = [j for j, i in enumerate(ids) if res.assignment[i] == test_name]
        g = evaluate_gap(X, y, task_type, tr, te, seed=seed)
        gg = g.get("gen_gap")
        if gg not in (None, ""):
            gaps.append(float(gg))
        lk = res.diagnostics.get("leakage")
        if lk not in (None, ""):
            leaks.append(float(lk))
    return {
        "alpha": float(alpha),
        "gap_mean": float(np.mean(gaps)) if gaps else float("nan"),
        "gap_std": float(np.std(gaps)) if gaps else float("nan"),
        "leakage_mean": float(np.mean(leaks)) if leaks else float("nan"),
        "n_ok": len(gaps),
    }


# --------------------------------------------------------------------------- #
# calibrator
# --------------------------------------------------------------------------- #
@dataclass
class GapCalibrator:
    """Calibration of realized gap vs. the hardness dial ``alpha``.

    Two engines, chosen by ``mode``:

    - ``"piecewise"`` (default when probe knots are present): a **monotone**
      piecewise-linear curve through the probe points. the alpha->gap curve
      is markedly *convex* (most of the gap opens up near alpha=1), so a straight
      line over-predicts interior gaps; the piecewise curve tracks the real shape
      and inverts far more accurately.
    - ``"linear"``: the 2-parameter fit ``gap ≈ b + a·alpha`` — kept as a compact
      summary (and the only option when no knots are supplied, e.g. unit tests).

    ``a`` may have either sign; all range logic is written sign-agnostically.
    ``achievable_range`` is the calibrated interval of predicted gaps; realized
    gaps can differ on new seeds or another model family.
    """

    b: float                       # linear intercept = fit gap at alpha=0
    a: float                       # linear slope     = fit gap(1) - fit gap(0)
    r2: float = float("nan")
    spearman: float = float("nan")
    probe_alphas: List[float] = field(default_factory=list)
    probe_gaps: List[float] = field(default_factory=list)
    probe_gap_std: List[float] = field(default_factory=list)
    dataset: str = ""
    mode: str = "auto"             # auto -> piecewise if >=2 knots else linear

    # ---- knots (monotone, sorted by alpha) --------------------------------- #
    @property
    def increasing(self) -> bool:
        """Direction of the dial: sign of the linear slope (Spearman as tie-break)."""
        if self.a != 0 and np.isfinite(self.a):
            return self.a > 0
        return not (np.isfinite(self.spearman) and self.spearman < 0)

    def _knots(self):
        """Sorted probe knots after isotonic regression, or None.

        The realized gap is noisy, so the knots are replaced by their isotonic
        (PAVA) fit in the calibration's direction — non-decreasing for a positive
        slope, non-increasing for a negative one — which makes the inverse
        well-defined without distorting the trend.
        """
        if (self.mode == "linear" or len(self.probe_alphas) < 2
                or len(self.probe_gaps) != len(self.probe_alphas)):
            return None
        cache_key = (
            self.mode,
            self.increasing,
            tuple(self.probe_alphas),
            tuple(self.probe_gaps),
        )
        cached = getattr(self, "_knots_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        from sklearn.isotonic import isotonic_regression

        aa = np.asarray(self.probe_alphas, dtype=float)
        gg = np.asarray(self.probe_gaps, dtype=float)
        order = np.argsort(aa)
        aa, gg = aa[order], gg[order]
        gg = isotonic_regression(gg, increasing=self.increasing)
        self._knots_cache = (cache_key, (aa, gg))
        return aa, gg

    def _use_piecewise(self) -> bool:
        return self._knots() is not None

    # ---- prediction / range ------------------------------------------------ #
    def predict(self, alpha: float) -> float:
        """Predicted gap at ``alpha`` (clamped to the calibrated [0,1] domain)."""
        a = float(np.clip(alpha, 0.0, 1.0))
        k = self._knots()
        if k is not None:
            aa, gg = k
            return float(np.interp(a, aa, gg))
        return self.b + self.a * a

    @property
    def gap_at_0(self) -> float:
        return self.predict(0.0)

    @property
    def gap_at_1(self) -> float:
        return self.predict(1.0)

    @property
    def achievable_range(self) -> Tuple[float, float]:
        lo, hi = self.gap_at_0, self.gap_at_1
        return (min(lo, hi), max(lo, hi))

    @property
    def controllable(self) -> bool:
        """Whether the dial has usable range (non-degenerate span)."""
        lo, hi = self.achievable_range
        return (hi - lo) > 1e-9

    # ---- inversion --------------------------------------------------------- #
    def invert(self, target_gap: float) -> "InversionResult":
        """Find the alpha whose predicted gap is closest to ``target_gap``.

        Returns an :class:`InversionResult` with the clamped alpha, whether the
        target was inside the achievable range, the predicted gap there, and a
        human-readable message. If the calibration is degenerate (flat curve) the
        dial cannot steer the gap and we return ``alpha=1`` (the hardest, default)
        with ``controllable=False``.
        """
        lo, hi = self.achievable_range
        tgt = float(target_gap)
        if not self.controllable:
            return InversionResult(
                alpha=1.0, in_range=False, controllable=False,
                predicted_gap=self.predict(1.0), target_gap=tgt,
                achievable_range=(lo, hi),
                message=(f"gap is not controllable here (span≈0); returning "
                         f"alpha=1.0 (hardest). Gap≈{self.gap_at_0:.3f} regardless."))

        k = self._knots()
        if k is not None:
            aa, gg = k
            # gg is monotone -> invert by interpolating alpha as a function of gap
            # (np.interp needs increasing x, so flip a decreasing curve); it clamps
            # to the endpoints outside the knot range.
            if not self.increasing:
                aa, gg = aa[::-1], gg[::-1]
            alpha = float(np.interp(tgt, gg, aa))
        else:
            alpha = float(np.clip((tgt - self.b) / self.a, 0.0, 1.0))
        alpha = float(np.clip(alpha, 0.0, 1.0))
        in_range = (lo - 1e-9) <= tgt <= (hi + 1e-9)
        pred = self.predict(alpha)
        if in_range:
            msg = f"target gap {tgt:.3f} -> alpha={alpha:.3f} (predicted gap {pred:.3f})."
        else:
            nearest = "max" if tgt > hi else "min"
            msg = (f"target gap {tgt:.3f} is OUTSIDE the achievable range "
                   f"[{lo:.3f}, {hi:.3f}]; clamped to the {nearest} at alpha={alpha:.3f} "
                   f"(predicted gap {pred:.3f}).")
        return InversionResult(alpha=alpha, in_range=in_range, controllable=True,
                               predicted_gap=pred, target_gap=tgt,
                               achievable_range=(lo, hi), message=msg)


@dataclass
class InversionResult:
    alpha: float
    in_range: bool
    controllable: bool
    predicted_gap: float
    target_gap: float
    achievable_range: Tuple[float, float]
    message: str


def calibrate_gap(feature_data: Dict, X: np.ndarray, y: np.ndarray, task_type: str,
                  alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
                  seeds: Sequence[int] = DEFAULT_SEEDS,
                  splits: Sequence[float] = (8, 2),
                  names: Sequence[str] = ("train", "test"),
                  dataset: str = "", verbose: bool = False) -> GapCalibrator:
    """Fit ``gap ≈ b + a·alpha`` from triplicate probe splits at ``alphas``.

    Computes the hardened (``alpha=1.0``) split once per seed and applies
    ``interpolate_to_random`` across ``alphas`` (identical to running
    ``split(..., hardness=alpha)`` per alpha, without repeating factorization
    and optimization). Reports R² and Spearman of the (alpha, gap) probe points.
    """
    from scipy.stats import spearmanr
    from lowrank.splitters import SplitSpec, split
    from lowrank.eval.model_eval import evaluate_gap
    from .optimize import interpolate_to_random

    ids = list(feature_data)
    names_list = list(names)
    train_name = "train" if "train" in names_list else names_list[0]
    test_name = "test" if "test" in names_list else names_list[-1]
    name_to_idx = {nm: idx for idx, nm in enumerate(names_list)}
    tr_idx, te_idx = name_to_idx[train_name], name_to_idx[test_name]

    base_labels = {}
    for seed in seeds:
        res = split(
            "lowrank",
            feature_data,
            SplitSpec(list(splits), names_list, seed=seed),
            leakage_diagnostic="none",
        )
        base_labels[seed] = np.array(
            [name_to_idx[res.assignment[i]] for i in ids], dtype=np.int64
        )

    probe_alphas: List[float] = []
    probe_gaps: List[float] = []
    probe_std: List[float] = []
    for alpha in alphas:
        gaps: List[float] = []
        for seed in seeds:
            lab = interpolate_to_random(base_labels[seed], float(alpha), seed=seed)
            tr = np.flatnonzero(lab == tr_idx)
            te = np.flatnonzero(lab == te_idx)
            g = evaluate_gap(X, y, task_type, tr, te, seed=seed)
            gg = g.get("gen_gap")
            if gg not in (None, ""):
                gaps.append(float(gg))
        if not gaps:
            if verbose:
                print(f"  [calibrate] alpha={alpha:.2f}: no valid gap, skipped")
            continue
        gap_mean = float(np.mean(gaps))
        gap_std = float(np.std(gaps))
        probe_alphas.append(float(alpha))
        probe_gaps.append(gap_mean)
        probe_std.append(gap_std)
        if verbose:
            print(f"  [calibrate] alpha={alpha:.2f}  gap={gap_mean:.3f}"
                  f"±{gap_std:.3f}")

    if len(probe_alphas) < 2:
        raise ValueError(
            f"need >=2 valid probe alphas to calibrate; got {len(probe_alphas)} "
            f"(dataset={dataset!r}). Check that the dataset has usable targets.")

    aa = np.asarray(probe_alphas, dtype=float)
    gg = np.asarray(probe_gaps, dtype=float)
    a, b = np.polyfit(aa, gg, 1)                     # gap ≈ a·alpha + b
    pred = a * aa + b
    ss_res = float(np.sum((gg - pred) ** 2))
    ss_tot = float(np.sum((gg - gg.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    rho = spearmanr(aa, gg).correlation if len(aa) >= 3 else float("nan")

    return GapCalibrator(b=float(b), a=float(a), r2=float(r2), spearman=float(rho),
                         probe_alphas=probe_alphas, probe_gaps=probe_gaps,
                         probe_gap_std=probe_std, dataset=dataset)


def invert_to_alpha(calibrator: GapCalibrator, target_gap: float) -> float:
    """Convenience: the clamped alpha for ``target_gap`` (see ``GapCalibrator.invert``)."""
    return calibrator.invert(target_gap).alpha


# --------------------------------------------------------------------------- #
# end-to-end convenience
# --------------------------------------------------------------------------- #
def split_for_gap(feature_data: Dict, target_gap: float, *,
                  X: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None,
                  task_type: Optional[str] = None,
                  calibrator: Optional[GapCalibrator] = None,
                  seed: int = 0, splits: Sequence[float] = (8, 2),
                  names: Sequence[str] = ("train", "test"),
                  alphas: Sequence[float] = DEFAULT_PROBE_ALPHAS,
                  cal_seeds: Sequence[int] = DEFAULT_SEEDS):
    """Return ``(SplitResult, InversionResult, GapCalibrator)`` for a target difficulty.

    Pass a precomputed ``calibrator`` to skip calibration (recommended when
    producing many splits for one dataset); otherwise supply ``X, y, task_type``
    and it will calibrate first. The returned split is produced at the inverted
    ``alpha`` via the public ``hardness`` knob.
    """
    from lowrank.splitters import SplitSpec, split

    if calibrator is None:
        if X is None or y is None or task_type is None:
            raise ValueError("provide a `calibrator`, or X/y/task_type to fit one")
        cal_seeds_list = list(cal_seeds)
        if seed in cal_seeds_list:
            base_seed = max(max(cal_seeds_list, default=0), seed) + 101
            cal_seeds_list = [base_seed + i for i in range(len(cal_seeds_list))]
        calibrator = calibrate_gap(feature_data, X, y, task_type,
                                   alphas=alphas, seeds=cal_seeds_list,
                                   splits=splits, names=names)
    inv = calibrator.invert(target_gap)
    res = split("lowrank", feature_data,
                SplitSpec(list(splits), list(names), seed=seed), hardness=inv.alpha)
    return res, inv, calibrator
