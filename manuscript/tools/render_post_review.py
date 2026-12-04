"""Validate preserved December observations and render per-dataset LaTeX tables.

No model fits, split reconstruction or pooled cross-target RMSE are performed.
Usage: python render_post_review.py --paper /path/to/paper
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATASETS = [('freesolv', 'FreeSolv', 'regression'), ('esol', 'ESOL', 'regression'),
            ('lipophilicity', 'Lipophilicity', 'regression'), ('bace', 'BACE', 'classification'),
            ('bbbp', 'BBBP', 'classification'), ('tox21', 'Tox21--NR-AR', 'classification')]
METHODS = [('random', 'Random'), ('scaffold', 'Scaffold'), ('lowrank_plain', 'Plain'),
           ('lowrank_stratified', 'Stratified'), ('lowrank_combined_rls', 'Combined (RLS)')]

def load_records():
    import math
    p = ROOT / 'evidence/post_review_validation.json'
    artifact = json.loads(p.read_text())
    rows = artifact['predictive']
    expected = {(d, m, s) for d, _, _ in DATASETS for m, _ in METHODS for s in range(5)}
    keys = [(x['dataset'], x['method'], x['seed']) for x in rows]
    if Counter(keys) != Counter(expected):
        raise ValueError('Predictive records must contain each of the 150 declared cases exactly once')
    for d, _, task in DATASETS:
        selected = [r for r in rows if r['dataset'] == d]
        if len({r['n'] for r in selected}) != 1 or any(r['task'] != task for r in selected):
            raise ValueError('Inconsistent retained population or task')
    for row in rows:
        for key in ['global_leak', 'nnl', 'shift', 'rf', 'xgb']:
            if not math.isfinite(row[key]):
                raise ValueError(f'Nonfinite {key}: {row["dataset"]}/{row["method"]}')
    return rows, p

def mean(rows, dataset, method, key):
    return statistics.mean(r[key] for r in rows if r['dataset'] == dataset and r['method'] == method)

def main():
    args = argparse.ArgumentParser()
    args.add_argument('--paper', type=Path, required=True)
    paper = args.parse_args().paper
    rows, input_path = load_records()
    main_lines = [r'\begin{table}[htbp]\centering\small', r'\setlength{\tabcolsep}{4pt}',
                  r'\begin{tabular}{lrrrrrr}\toprule',
                  r' & \multicolumn{2}{c}{Random forest} & \multicolumn{2}{c}{XGBoost} & \multicolumn{2}{c}{Target shift}\\',
                  r'Dataset & Plain & Strat. & Plain & Strat. & Plain & Strat.\\\midrule',
                  r'\multicolumn{7}{l}{Regression: per-dataset RMSE ($\downarrow$)}\\']
    for index, (d, label, task) in enumerate(DATASETS):
        if index == 3:
            main_lines += [r'\midrule', r'\multicolumn{7}{l}{Classification: ROC-AUC ($\uparrow$)}\\']
        vals = [mean(rows, d, m, k) for k in ['rf', 'xgb', 'shift']
                for m in ['lowrank_plain', 'lowrank_stratified']]
        main_lines.append(label + ' & ' + ' & '.join(f'{v:.3f}' for v in vals) + r'\\')
    main_lines += [r'\bottomrule\end{tabular}',
      r'\caption{Post-freeze predictive sensitivity study: plain versus label-stratified low rank. Entries are means over five paired split/model seeds, not pooled scores across datasets. Regression RMSE retains the original target scale for each dataset. Shift is standardized train--test mean difference for regression and absolute class-prevalence difference for classification. Values rounded to 0.000 need not be exactly zero. All five methods, retained populations, seed SDs and paired changes appear in the supplementary section ``Post-freeze predictive sensitivity study\textquotedblright.}',
      r'\label{tab:real-predictive}\end{table}']
    (paper / 'post_review_predictive_table.tex').write_text('\n'.join(main_lines) + '\n')
    si = []
    for d, label, task in DATASETS:
        n = next(r['n'] for r in rows if r['dataset'] == d)
        si += [r'\begin{table}[htbp]\centering\small', r'\setlength{\tabcolsep}{3pt}',
               r'\begin{tabular}{lrrrrr}\toprule', r'Split & $L_S$ & Nearest & Shift & RF & XGB\\\midrule']
        for method, name in METHODS:
            selected = [r for r in rows if r['dataset'] == d and r['method'] == method]
            vals = [rf'${statistics.mean(r[k] for r in selected):.3f}\pm{statistics.stdev(r[k] for r in selected):.3f}$'
                    for k in ['global_leak', 'nnl', 'shift', 'rf', 'xgb']]
            si.append(name + ' & ' + ' & '.join(vals) + r'\\')
        metric = 'RMSE' if task == 'regression' else 'ROC-AUC'
        si += [r'\bottomrule\end{tabular}',
               rf'\caption{{{label}: {n:,} finite-label records; RF and XGB report {metric}. Entries are mean $\pm$ sample SD over five seeds. SD combines split and learner variation because the same seed indexes both; it is not a confidence interval. Global is the raw cross-fold similarity fraction $L_S$, without random-expectation normalization, Nearest is exact mean maximum test-to-training Tanimoto, and Shift uses the definition in the main predictive table.}}',
               rf'\label{{tab:predictive-{d}}}\end{{table}}']
    si += [r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{lrrrr}\toprule',
           r'Dataset & $\Delta$ RF & SD & $\Delta$ XGB & SD\\\midrule']
    for d, label, task in DATASETS:
        result = []
        for key in ['rf', 'xgb']:
            by_method = {m: {r['seed']: r[key] for r in rows if r['dataset']==d and r['method']==m}
                         for m in ['lowrank_plain', 'lowrank_stratified']}
            deltas = [by_method['lowrank_stratified'][s] - by_method['lowrank_plain'][s] for s in range(5)]
            result += [f'{statistics.mean(deltas):+.3f}', f'{statistics.stdev(deltas):.3f}']
        si.append(label + ' & ' + ' & '.join(result) + r'\\')
    si += [r'\bottomrule\end{tabular}',r'\caption{Paired stratified-minus-plain changes for each dataset, with sample SD of the five paired changes. Positive changes increase RMSE for regression and increase ROC-AUC for classification. No cross-dataset raw-RMSE average or hypothesis test is reported.}',r'\label{tab:predictive-paired}\end{table}']
    (paper / 'post_review_predictive_per_dataset.tex').write_text('\n'.join(si) + '\n')
    manifest = {'review_date':'2026-12-03','input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),
                'predictive_cases':len(rows),'sampling_cases':len(json.loads(input_path.read_text())['rls_p3']),
                'summary':'Per-dataset means, sample SD (ddof=1), and paired stratified-minus-plain changes',
                'historical_producer':'Original script identifies e02a347+; exact dirty producer state was not preserved',
                'limitations':['Historical assignments, realized fold counts, fitted models and full environment are absent from this extension artifact',
                               'No historic assignments or counts have been inferred or regenerated as original evidence',
                               'Post-freeze observations are descriptive and distinct from the frozen dev3 controls']}
    (ROOT / 'evidence/report_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Validated 150 predictive observations; wrote per-dataset means, sample SDs and paired comparisons.')

if __name__ == '__main__':
    main()
