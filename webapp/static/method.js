'use strict';
// Rounded observations transcribed from the frozen manuscript tables, not live timings.
const BENCHMARKS = {
  chembl4000: {name: 'ChEMBL · 4,000 entities', dense: 1.38, factor: 1.08, denseSD: .21, factorSD: .03, rss: [.92, .82], ratio: 1.0003},
  chembl16000: {name: 'ChEMBL · 16,000 entities', dense: 23.79, factor: 4.52, denseSD: 3.01, factorSD: .08, rss: [3.93, 1.36], ratio: 1.0004},
  chembl32000: {name: 'ChEMBL · 32,000 entities', dense: 82.68, factor: 8.74, denseSD: 1.93, factorSD: .08, rss: [12.04, 1.83], ratio: 1.0004},
  freesolv: {name: 'FreeSolv · 642 entities', dense: .03, factor: .18, score: [.420, .420]},
  esol: {name: 'ESOL · 1,128 entities', dense: .08, factor: .20, score: [.527, .527]},
  bace: {name: 'BACE · 1,513 entities', dense: .12, factor: .25, score: [.752, .752]},
  bbbp: {name: 'BBBP · 2,039 entities', dense: .28, factor: .30, score: [.694, .695]},
  lipophilicity: {name: 'Lipophilicity · 4,200 entities', dense: 1.59, factor: .65, score: [.795, .795]},
  tox21: {name: 'Tox21 · 7,823 entities', dense: 6.72, factor: 1.14, score: [.567, .565]},
};
const POLICIES = {
  native: {global: .835, nearest: .292, note: 'Native connected components at Tanimoto threshold 0.4.'},
  counts: {global: .622, nearest: .364, note: 'Same counts, more admissible partitions: aggregate overlap falls, but close-neighbor exposure rises. Components may break.'},
  groups: {global: .784, nearest: .291, note: 'Same groups and counts: aggregate overlap improves while nearest-training similarity remains almost unchanged.'},
};
function renderBenchmark() {
  const b = BENCHMARKS[document.getElementById('benchmark').value];
  document.getElementById('benchmark-title').textContent = b.name;
  const max = Math.max(b.dense, b.factor);
  document.getElementById('timing-bars').innerHTML = [
    ['Dense', b.dense, b.denseSD, 'dense'], ['Factor', b.factor, b.factorSD, 'compact'],
  ].map(([label, seconds, sd, style]) => `<div class="bar-row"><span>${label}</span><div class="bar-track" aria-hidden="true"><div class="bar ${style}" style="width:${100 * seconds / max}%"></div></div><span class="bar-value">${seconds.toFixed(2)}${sd === undefined ? '' : ' ± ' + sd.toFixed(2)} s</span></div>`).join('');
  const speed = b.dense / b.factor;
  const speedValue = speed >= 1 ? `${speed.toFixed(1)}× faster` : `${(1 / speed).toFixed(1)}× slower`;
  const second = b.rss ? `<strong>${b.rss[0].toFixed(2)} / ${b.rss[1].toFixed(2)}</strong><span>Peak RSS in GiB · dense / factor</span>` : `<strong>${b.score[0].toFixed(3)} / ${b.score[1].toFixed(3)}</strong><span>Original-kernel global score · dense / factor</span>`;
  document.getElementById('benchmark-facts').innerHTML = `<div><strong>${speedValue}</strong><span>Factor vs. dense mean runtime</span></div><div>${second}</div>`;
  document.getElementById('benchmark-note').textContent = b.ratio ? `Original-kernel cut ratio (factor / dense): ${b.ratio.toFixed(4)}. Bars show mean ± SD over three seeds; RSS is the mean before auditing.` : 'Times and global scores are three-seed means. Scores are normalized by count-matched random expectation. Dense optimization can be faster on small datasets.';
}
document.getElementById('benchmark').addEventListener('change', renderBenchmark);
renderBenchmark();
document.querySelectorAll('[data-policy]').forEach(button => button.addEventListener('click', () => {
  const policy = POLICIES[button.dataset.policy];
  document.querySelectorAll('[data-policy]').forEach(other => other.setAttribute('aria-pressed', String(button === other)));
  document.getElementById('global-value').textContent = policy.global.toFixed(3);
  document.getElementById('nearest-value').textContent = policy.nearest.toFixed(3);
  document.getElementById('policy-note').textContent = policy.note;
}));
// Deterministic explanatory artwork, deliberately separate from the measured results.
[['kernel-art', 100, 10], ['factor-art', 30, 3], ['transpose-art', 30, 10]].forEach(([id, count, columns]) => {
  const el = document.getElementById(id);
  for (let i = 0; i < count; i++) {
    const cell = document.createElement('i');
    const sameBlock = Math.floor((i % columns) / 3) === Math.floor(Math.floor(i / columns) / 3);
    cell.style.opacity = String(sameBlock ? .8 : .12 + ((i * 17) % 5) * .065);
    el.appendChild(cell);
  }
});
