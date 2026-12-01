# Changes

## Unreleased

- Critical-review correctness and efficiency hardening:
  - `_cut_acceptance` never falls back to an uncalibrated point estimate when
    sampled `cut_relative_error` has `ci95=None` (`insufficient_mass`), preserving
    finite-sample coverage guarantees.
  - Importance-reweighted recursive ridge-leverage-score sampling (`landmark="rls"`)
    using Horvitz–Thompson-scaled `D W D` and adaptive spectral-tail ridge `lam`,
    and honoring explicit `power_landmarks=False`.
  - `must_link_groups(..., linkage="centroid")` now compares exact mean
    cross-cluster factor similarity against `tau**kernel_power`.
  - `interpolate_groups_to_random` re-packs heterogeneous groups when pairwise
    swaps are blocked at exact counts (`epsilon=0.0`), preserving intact groups
    and capacities.
  - `local.py` (`normalize_components`, `SparseTerm`) now supports CSR sparse
    factors and consistent `fold_weights` across Lloyd, FM, and grouped paths.
  - Stratified `interpolate_to_random(..., strata=...)` preserves per-stratum
    counts under `hardness < 1`, and `_build_strata_plan` bounds per-stratum
    corridors so independent assignments cannot violate the global corridor.
  - `LowRankNDSplitter` now deduplicates entity IDs before building feature
    matrices (`_deduplicated_axis_features`), preserving exact record-weighted
    Euclidean standardization without allocating an `(n, d)` matrix.
  - Symmetric swap search in `_weighted_polish`, per-target-fold boundary pooling
    in `_batched_swap_polish`, `torch.long` fold-size counters in FM loops,
    float64 accumulation in `FactorOps.batched_sums(precise=True)`, chunked
    `normalize_cosine`, `svds` sparse spectral basis for `r > 512`, cached
    `GapCalibrator._knots()`, single-split-per-seed `calibrate_gap`, skipped
    redundant ungrouped FM warm-start polish, eliminated wasted `ops.mass` calls
    in `fm_polish` and GPU bool allocations in `tiled_neighbours`, and exposed
    `linearization`, `device`, `"local_graph_s"` timing, and n-D `leakage_diagnostic`.
- Boundary-pool refinement (`_batched_fm_polish` and `_batched_swap_polish`) for
  dense factors above 256 rows, reducing per-move/swap cost from $O(nr)$ to $O(Cr)$
  with periodic $O(nkr)$ pool refreshes while preserving exact monotonicity.
- Recursive ridge-leverage-score Nyström landmark sampling (`landmark="rls"`),
  supporting incremental rank extension and powered kernels.
- Precomputed metric norms/cardinalities and CUDA `fp16` exact binary Tanimoto
  dot products in `tiled_neighbours`.
- Exposed `group_break_mode="singletons" | "bisect"` and
  `hardness_mode="point" | "group"` in `LowRankSplitter`; added contracted sparse
  local penalty support (`local=`) in `grouped_split`; added `strata`,
  `power_landmarks`, `cut_rel_tol`, `cut_abs_floor`, and stage `timings` parity
  to `LowRankNDSplitter`.
- Cut-relative audit: `cut_relative_error`, an `acceptance` verdict with an
  absolute-error floor, and an explicit `unresolved_low_cut_mass` state (the
  mass-normalized `relative_pair_mae` is kept for comparison), now wired into
  `nystrom_features` and `LowRankSplitter` via `rank_check="cut_relative_error"`,
  `cut_rel_tol`, and `cut_abs_floor`.
- Batched multi-restart `balanced_lloyd` (`FactorOps.batched_mass`), fusing
  fold-sum GEMMs across active restarts and using float64 fold-sum accumulation
  above 65,536 rows to prevent float32 sum absorption at million-point scale.
- Spectral and hybrid restart initializations (`init="spectral" | "hybrid"`) using
  centered principal directions of $B$, plus bidirectional (forward and
  minority-first) multi-way peel selection in `balanced_assign` and `corridor_assign`.
- Stratified low-rank splitting (`strata` parameter) enforcing per-stratum fold
  capacities in Lloyd and pairwise swaps while minimizing global factor leakage.
- Precomputed row norms/cardinalities in `_LandmarkSampler`, batched oversampled
  `landmark="kmeans||"`, and `power_landmarks=True` for powered kernels.
- Exact `must_link` neighbour search now routes through 2D-tiled `tiled_neighbours`
  (respecting `must_link_row_block`, `must_link_ref_block`, and GPU acceleration);
  added factor-space centroid linkage (`must_link_linkage="centroid"`), partial
  group bisection (`break_mode="bisect"`), and group-preserving hardness
  interpolation (`interpolate_groups_to_random`).
- Pre-allocated move buffer in `fiduccia_mattheyses_loop`, incremental fold-member
  updates in `swap_polish`, batched `ops.block` candidate evaluation in
  `_weighted_polish`, and sparse CSR fold aggregation in `FactorOps.sums`.
- Direct `(ids, X)` and 2-D `np.ndarray` inputs accepted by `feature_matrix_from_dict`
  to avoid dictionary boxing overhead at scale; hoisted RDKit `GetMorganGenerator`
  out of per-molecule loops; standardized Euclidean features in `tail_report`;
  enforced disjoint calibration/evaluation seeds in `split_for_gap`.
- `SplitResult.split_indices()` without `ids` now uses input (insertion) order;
  sorted keys put string IDs in text order (`"10"` before `"2"`).
- The grouped path applies the same `fm_max_n` cap to FM polishing as the
  ungrouped path.
- ECFP fingerprints use RDKit's `MorganGenerator` (bit-identical to the
  deprecated `GetMorganFingerprintAsBitVect`, checked on 4,200 molecules).
- Build requires `setuptools>=77` (the PEP 639 `license = "MIT"` string form).
- `_kmeanspp_landmarks` is no longer listed in `lowrank.__all__` (still importable).

## Development and repository usability: 0.2.0.dev4

- Batched exact-count shortlist similarity evaluation; paired correctness and
  cost evidence is retained under `history/v0.2.0.dev4-evidence`.
- Installed `lowrank-split` command, actionable CLI input errors, and rejection
  of malformed fold geometry/duplicate IDs before assignment construction.
- Scientific kernels, valid-input defaults and frozen publication producers are
  unchanged by the repository usability pass.

## Joint accuracy/cost policy: 0.2.0.dev3

- Optional joint rank/probe allocation distinguishes established approximation
  error from uncertainty, with finite-grid selection coverage and an independent
  final audit. The fixed-probe default is preserved.
- Explicit probe maxima, allocation history, actual pair-evaluation counts and
  visible budget failures support accuracy/cost comparisons. See JOINT_BUDGET.md.

## Correctness review: 0.2.0.dev2

- Support-aware exact checks and bounded empirical-Bernstein ratio intervals
  replace zero-width normal intervals for rare similarity/leakage events.
- Dense/aligned cosine kernels share stable normalization; large finite inputs
  avoid norm overflow. Euclidean preprocessing avoids variance overflow.
- Binary Tanimoto and finite feature contracts apply across factorization,
  scoring, neighbours and exact refinement. Undefined relative scores use null.
- Visible warn/raise/explicit-return policies for unestablished rank tolerance.
- Cut-aligned selection audits the returned partition, including fold weights.
  It reuses landmarks/kernel blocks and uses a larger default sampling count.
- Candidate refinement precedes restart selection, with a two-candidate public
  default and an explicit all-candidates option.
- Exact sparse n-D identity factors and record-weighted feature deduplication
  remove the dense records-by-identities allocation.
- Exact cosine feature maps avoid unnecessary Nyström work when dimensions fit.
- Symmetric fold-pair policies apply to optimization and weighted diagnostics.
- Reusable exact-backend calibration decisions retain complete cost reporting.
- A supplied-date/order helper preserves ties and returns exact matched counts;
  synthetic helper tests are not presented as real chronological validation.

## Development: 0.2.0.dev1

- Opt-in empirical adaptive rank with independent pair audit, explicit unmet
  tolerances, factor-array budget planning and tiled kernel construction.
- Distinct landmarks and float64, rank-revealing landmark eigensystems; avoid
  amplifying null directions in duplicate or degenerate inputs.
- Original-kernel sampled leakage estimates with Monte Carlo uncertainty;
  explicit exact/sampled/auto/disabled diagnostic modes.
- Supplied entity groups and strict preservation with a bounded, single-threaded
  capacity-feasibility fallback; distinguish proven infeasibility from timeout.
- Experimental normalized global plus positive pairwise local objective, checked
  against dense references; disabled by default, pending comparative evidence.
- Audited exact/ANN selection with sampled recall and complete construction costs.
- Repair missing/repeated/self ANN candidate rows using exact tiled queries;
  the full molecular native audit identified and verifies this case.
- Preserve frozen publication evidence and the running website. Development
  capabilities are not retroactively claimed by the v0.1.0 manuscript.

## Publication review, 21 October 2026

- Capacity repair considers every donor/recipient pair directly reducing a
  violation before breaking a group. Valid moves may exceed the original excess
  or deficit. Group preservation remains conditional under greedy repair.
- CPU FM refinement copies input labels, matching the nonmutating GPU behavior.
- Default low-rank and n-D splits preserve exact target counts. Explicit
  `allowed_size_imbalance` or `balance_slack` enables a corridor;
  `SplitSpec.epsilon` no longer silently relaxes the default. This changes calls
  relying on the older implicit relaxation.
- Ratios that round to an empty fold raise before factorization.
- NN leakage defaults to CPU with an explicit `device` option. The raw score is
  bounded by one; its random-normalized ratio is not.

Earlier implementation corrections and experiment provenance remain in the
manuscript package's source snapshots and reproduction manifests.
