"""Render the five active manuscript figures from preserved observations.

Run: python tools/render_figures.py --paper paper
The uncropped 6.5-inch PDF canvas matches the LaTeX inclusion width, preserving
18 pt text in the manuscript. No fitting or experimental computation occurs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, PURPLE, GRAY = '#0072B2', '#D55E00', '#009E73', '#8863AC', '#687680'
METHODS = [('plain', None, 'Plain', BLUE, 'o'),
           ('combined', None, 'Combined', ORANGE, 'D'),
           ('repaired_graph', 16, 'Graph 16', GRAY, '^'),
           ('repaired_graph', 32, 'Graph 32', GREEN, 's'),
           ('repaired_graph', 128, 'Graph 128', PURPLE, 'v')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 18,
    'axes.labelsize': 18, 'axes.titlesize': 18, 'xtick.labelsize': 18,
    'ytick.labelsize': 18, 'legend.fontsize': 18, 'figure.titlesize': 18,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .8, 'lines.linewidth': 1.6, 'pdf.fonttype': 42,
    'savefig.dpi': 160})


def load_data():
    path = ROOT / 'evidence/figure_observations.json'
    provenance = json.loads((ROOT / 'evidence/figure_provenance.json').read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != provenance['sha256']:
        raise ValueError('Preserved figure observations differ from their source checksum')
    data = json.loads(path.read_text())
    assert [len(data[k]) for k in ['fidelity', 'quality', 'scaling', 'deployment']] == [4, 60, 5, 8]
    return data


def title(ax, text):
    ax.set_title(text, loc='left', pad=12, fontweight='bold')


def grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color='#E4E8EB', linewidth=.65)
    ax.tick_params(length=3, pad=5)


def save(fig, name, out, audits):
    """Check all visible text and axes before exporting an uncropped canvas."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
             and t.get_window_extent(renderer).width > 0]
    overlaps, clipped = [], []
    for i, a in enumerate(texts):
        box = a.get_window_extent(renderer)
        if abs(a.get_fontsize() - 18) > .001:
            raise ValueError(f'{name}: text is not 18 pt: {a.get_text()}')
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            clipped.append(a.get_text())
        for b in texts[i+1:]:
            inter = box.intersection(box, b.get_window_extent(renderer))
            if inter is not None and inter.width > 1 and inter.height > 1:
                overlaps.append([a.get_text(), b.get_text()])
    panel_overlaps = []
    panels = [ax for ax in fig.axes if ax.axison]
    for i, ax in enumerate(panels):
        box = ax.get_window_extent(renderer)
        for other in panels[i+1:]:
            inter = box.intersection(box, other.get_window_extent(renderer))
            if inter is not None and inter.width > 1 and inter.height > 1:
                panel_overlaps.append('axes')
        for t in texts:
            if t.axes is ax:
                continue
            inter = box.intersection(box, t.get_window_extent(renderer))
            if inter is not None and inter.width > 1 and inter.height > 1:
                panel_overlaps.append(t.get_text())
    if overlaps or clipped or panel_overlaps:
        raise ValueError(f'{name}: overlaps={overlaps}; clipped={clipped}; panel_overlaps={panel_overlaps}')
    assert fig.get_figwidth() == 6.5
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out / f'{name}.png')
    # Verify actual PDF typography, including any font fallback or math scaling.
    import fitz
    doc = fitz.open(out / f'{name}.pdf')
    spans = [s for b in doc[0].get_text('dict')['blocks'] if 'lines' in b
             for line in b['lines'] for s in line['spans'] if s['text'].strip()]
    sizes = sorted({round(s['size'], 3) for s in spans})
    if sizes != [18.0] or abs(doc[0].rect.width - 468) > .01:
        raise ValueError(f'{name}: unexpected PDF font sizes or page width: {sizes}')
    audits.append({'figure': name, 'width_inches': 6.5, 'height_inches': fig.get_figheight(),
        'pdf_font_sizes_pt': sizes, 'text_overlaps': overlaps,
        'clipped_text': clipped, 'panel_overlaps': panel_overlaps,
        'sha256': hashlib.sha256((out / f'{name}.pdf').read_bytes()).hexdigest()})
    plt.close(fig)


def concept(out, audits):
    fig = plt.figure(figsize=(6.5, 5.8))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    # Illustrative block kernel and its narrow factor, rather than decorative bars.
    n = 20
    labels = np.repeat([0, 1, 2], [16, 2, 2])
    kernel = .16 + .75 * (labels[:, None] == labels[None, :])
    ax.imshow(kernel, extent=(.04, .23, .69, .94), cmap='Blues', vmin=0, vmax=1, aspect='auto')
    factor = np.eye(3)[labels] * .85 + .1
    ax.imshow(factor, extent=(.32, .39, .69, .94), cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.annotate('', (.31, .815), (.245, .815), arrowprops={'arrowstyle': '->', 'color': GRAY, 'lw': 1.5})
    ax.text(.47, .90, '1  Compress', weight='bold', va='center')
    ax.text(.47, .81, 'Kernel → factors', va='center')
    ax.text(.47, .72, 'S ≈ BBᵀ', va='center')
    for lo, hi, color in [(0, 16, BLUE), (16, 18, GREEN), (18, 20, ORANGE)]:
        ax.add_patch(Rectangle((.04, .38 + (20-hi)*.012), .35, (hi-lo)*.012,
                               facecolor=color, edgecolor='white', lw=1))
    for i in range(1, 20):
        ax.plot([.04, .39], [.38+i*.012]*2, color='white', lw=.35)
    ax.text(.47, .59, '2  Optimize', weight='bold', va='center')
    ax.text(.47, .50, 'Respect capacities', va='center')
    ax.text(.47, .41, 'Update fold sums', va='center')
    ax.text(.04, .28, '3  Audit on the original kernel', weight='bold', va='center')
    for y, tag, text, color in [(.20, 'G', 'Global overlap', BLUE),
                               (.12, 'L', 'Nearest training match', ORANGE),
                               (.04, 'F', 'Cut approximation error', GREEN)]:
        ax.text(.07, y, tag, color=color, weight='bold', va='center')
        ax.text(.16, y, text, va='center')
    for y in [.655, .335]:
        ax.plot([.04, .95], [y, y], color='#DDE3E8', lw=.8)
    save(fig, 'concept', out, audits)


def fidelity(data, out, audits):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 4.3), sharey=True)
    fig.subplots_adjust(left=.14, right=.97, bottom=.24, top=.74, wspace=.36)
    for ax, denominator, heading in zip(axes, ['total_mass', 'true_cut'], ['A  Kernel mass', 'B  True cut']):
        for power, color, marker in [(1, BLUE, 'o'), (3, ORANGE, 's')]:
            row = next(r for r in data['fidelity'] if r['power'] == power and r['denominator'] == denominator)
            ax.plot(row['ranks'], row['percent'], color=color, marker=marker, ms=6)
        ax.axvline(256, ls=':', color=GRAY, lw=1)
        ax.set(xscale='log', yscale='log', ylim=(.2, 130), xlim=(26, 640))
        ax.set_xticks([32, 128, 512], ['32', '128', '512'])
        ax.set_yticks([1, 10, 100], ['1', '10', '100'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        title(ax, heading)
        grid(ax)
    axes[0].set_ylabel('Max cut error (%)')
    fig.supxlabel('Landmarks', y=.04, fontsize=18)
    fig.legend([Line2D([], [], color=BLUE, marker='o'), Line2D([], [], color=ORANGE, marker='s')],
               ['Ordinary kernel', 'Cubed kernel'], loc='upper center', bbox_to_anchor=(.53, 1),
               ncol=2, frameon=False, columnspacing=1, handlelength=1.1)
    save(fig, 'fidelity', out, audits)


def quality(data, out, audits):
    fig, axes = plt.subplots(3, 2, figsize=(6.5, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.15, right=.97, bottom=.22, top=.94, hspace=.42, wspace=.20)
    datasets = [('freesolv', 'FreeSolv'), ('esol', 'ESOL'), ('bace', 'BACE'),
                ('bbbp', 'BBBP'), ('lipophilicity', 'Lipophilicity'), ('tox21', 'Tox21')]
    for ax, (dataset, name) in zip(axes.flat, datasets):
        for method, degree, label, color, marker in METHODS:
            selected = [r for r in data['quality'] if r['dataset'] == 'moleculenet_'+dataset
                        and r['method'] == method and r['degree'] == degree]
            x = next(r for r in selected if r['metric'] == 'global_relative')
            y = next(r for r in selected if r['metric'] == 'mean_nearest')
            ax.errorbar(x['mean'], y['mean'], xerr=x['sd'], yerr=y['sd'],
                        fmt=marker, color=color, ms=6, capsize=2, elinewidth=1)
        ax.set(xlim=(.35, 1.03), ylim=(.10, .60))
        ax.set_xticks([.4, .7, 1], ['0.4', '0.7', '1.0'])
        ax.set_yticks([.2, .4, .6], ['0.2', '0.4', '0.6'])
        ax.axvline(1, ls=':', color=GRAY, lw=1)
        title(ax, name)
        grid(ax, 'both')
    fig.supylabel('Nearest-training similarity ↓', x=.015, fontsize=18)
    fig.supxlabel('Global overlap / random ↓', y=.12, fontsize=18)
    fig.legend([Line2D([], [], color=c, marker=m, linestyle='none', markersize=7)
                for _, _, _, c, m in METHODS], [m[2] for m in METHODS],
               loc='lower center', bbox_to_anchor=(.52, .005), ncol=3, frameon=False,
               handlelength=.6, columnspacing=.7, handletextpad=.35, labelspacing=.45)
    save(fig, 'quality', out, audits)


def scaling(data, out, audits):
    fig = plt.figure(figsize=(6.5, 6.1))
    ax = fig.add_axes([.18, .51, .76, .31])
    for eps, color, marker, label in [(0, BLUE, 'o', 'Exact counts'), (.01, ORANGE, 's', '1% corridor')]:
        rows = sorted([r for r in data['scaling'] if r['cores'] == 2 and r['epsilon'] == eps], key=lambda r:r['n'])
        for row in rows:
            ax.scatter([row['n']]*len(row['seconds']), row['seconds'], color=color, s=22, alpha=.5)
        ax.plot([r['n'] for r in rows], [r['median'] for r in rows], color=color, marker=marker,
                ms=6, label=label)
    ax.set(xscale='log', yscale='log', xlim=(7500, 135000), ylim=(2, 1500), ylabel='Time (s)')
    ax.set_xticks([10000, 100000], ['10,000', '100,000'])
    ax.set_yticks([10, 100, 1000], ['10', '100', '1,000'])
    ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('Molecules', labelpad=5)
    title(ax, 'A  Two cores · same host')
    grid(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.55, 1),
               ncol=2, frameon=False, handlelength=1, columnspacing=.8)
    large = next(r for r in data['scaling'] if r['cores'] == 32)
    bx = fig.add_axes([.18, .14, .76, .15])
    for row_y, sec in zip([-.18, 0, .18], large['seconds']):
        bx.scatter(sec, row_y, color=PURPLE, s=40)
    bx.axvline(large['median'], color=PURPLE, lw=1.2, ls=':')
    bx.set(xlim=(0, 330), ylim=(-.5, .5), yticks=[], xlabel='Time (s)')
    bx.set_xticks([0, 100, 200, 300])
    bx.spines['left'].set_visible(False)
    title(bx, 'B  2M molecules · 32 cores')
    grid(bx, 'x')
    save(fig, 'cpu_scaling', out, audits)


def deployment(data, out, audits):
    fig = plt.figure(figsize=(6.5, 6.8))
    methods = ['random', 'plain', 'combined', 'oracle_family_holdout']
    labels = ['Random', 'Plain', 'Combined', 'Family ref.']
    cohorts = ['interpolation', 'new_family']
    # Counts communicate the finite sample directly, including 0/20 and 20/20.
    ax = fig.add_axes([.30, .60, .65, .27])
    agreement = np.array([[next(r['agreement'] for r in data['deployment']
                        if r['method'] == m and r['cohort'] == c) for c in cohorts] for m in methods])
    ax.imshow(agreement, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for i, method in enumerate(methods):
        for j, cohort in enumerate(cohorts):
            row = next(r for r in data['deployment'] if r['method']==method and r['cohort']==cohort)
            ax.text(j, i, f"{round(row['agreement']*row['instances'])}/{row['instances']}",
                    ha='center', va='center', color='white' if agreement[i,j]>.65 else '#243746')
    ax.set_xticks([0, 1], ['Known', 'New'])
    ax.xaxis.tick_top(); ax.tick_params(axis='x', length=0, pad=7)
    ax.set_yticks(range(4), labels); ax.tick_params(axis='y', length=0)
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.30, .96, 'A  Model-ranking agreement', weight='bold', va='top')
    bx = fig.add_axes([.30, .17, .65, .27])
    for j, cohort, color, marker in [(0, 'interpolation', BLUE, 'o'), (1, 'new_family', ORANGE, 's')]:
        for i, method in enumerate(methods):
            row = next(r for r in data['deployment'] if r['method']==method and r['cohort']==cohort)
            mean, (lo, hi) = row['mean_bias'], row['ci']
            bx.errorbar(mean, i+(j-.5)*.28, xerr=[[mean-lo], [hi-mean]], fmt=marker,
                        color=color, ms=6, capsize=2, elinewidth=1.2)
    bx.axvline(0, color=GRAY, ls=':', lw=1)
    bx.set(xlim=(-1.2, 1.25), ylim=(3.5, -.5), xlabel='Test − cohort RMSE')
    bx.set_xticks([-1, 0, 1], ['−1', '0', '1'])
    bx.set_yticks(range(4), labels); bx.tick_params(axis='y', length=0)
    title(bx, 'B  Error-estimation bias')
    grid(bx, 'x')
    fig.legend([Line2D([], [], color=BLUE, marker='o', linestyle='none'),
                Line2D([], [], color=ORANGE, marker='s', linestyle='none')],
               ['Known families', 'New families'], loc='lower center', bbox_to_anchor=(.53, 0),
               ncol=2, frameon=False, handlelength=.7, columnspacing=.8, handletextpad=.4)
    save(fig, 'deployment', out, audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', type=Path, default=ROOT/'paper')
    args = parser.parse_args()
    data = load_data()
    out = args.paper / 'figures/systematic'
    audits = []
    concept(out, audits)
    for render in [fidelity, quality, scaling, deployment]:
        render(data, out, audits)
    (args.paper.parent / 'figure_audit.json').write_text(json.dumps(audits, indent=2)+'\n')
    print('Rendered five figures: 18 pt PDF text; no text overlaps or clipping.')


if __name__ == '__main__':
    main()
