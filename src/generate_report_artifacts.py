from __future__ import annotations
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
TABLES = ROOT / 'tables'
TABLES.mkdir(exist_ok=True)


def esc(x: str) -> str:
    return (str(x).replace('\\', r'\textbackslash{}')
                  .replace('&', r'\&')
                  .replace('%', r'\%')
                  .replace('_', r'\_'))

meta = json.loads((RES / 'experiment_metadata.json').read_text())
train = json.loads((ROOT / 'models' / 'training_metadata.json').read_text())
sca = json.loads((RES / 'sca_solver_validation.json').read_text())
actual_epochs = len(train['history'])

rows = [
    ('Network', 'Users and resource blocks', f"{meta['users']} users, {meta['resource_blocks']} RBs", 'Two users per NOMA group'),
    ('Network', 'Normalized total and per-RB power', f"{meta['total_power']:.0f} and {meta['total_power']/meta['resource_blocks']:.0f}", 'Default operating point'),
    ('Network', 'Noise power', f"{meta['noise_power']:.0f}", 'Noise-normalized effective channel'),
    ('Network', 'Residual SIC factor', f"{meta['residual_sic']:.2f}", 'Swept from 0 to 0.12'),
    ('SWIPT', 'NOMA first-decoded power share', f"[{meta['alpha_min']:.2f}, {meta['alpha_max']:.2f}]", 'Continuous SCA decision interval'),
    ('SWIPT', 'Information power-splitting ratio', f"[{meta['rho_min']:.2f}, {meta['rho_max']:.2f}]", 'Maximum feasible value set by the EH floor'),
    ('SWIPT', 'EH saturation and half-saturation', f"{meta['eh_max']:.0f} and {meta['eh_half_sat']:.2f}", r'$E(z)=z/(z+1.25)$'),
    ('QoS', 'Rate targets', '0.35, 0.50, 0.65, 0.80', 'bit/s/Hz'),
    ('QoS', 'Energy targets', '0.08, 0.12, 0.16, 0.20', 'Normalized harvested energy'),
    ('SCA', 'Maximum iterations', str(meta['sca_max_iter']), 'Fixed directed SIC graph'),
    ('SCA', 'Power and objective tolerances', f"{meta['sca_tol']:.0e} and {meta['sca_obj_tol']:.0e}", 'Termination tests'),
    ('SCA', 'Bisection iterations', str(meta['sca_bisect_iter']), 'Convex surrogate boundary solve'),
    ('Dynamics', 'AR coefficient and shock probability', f"{meta['ar_coefficient']:.2f} and 0.04", 'Default trajectory'),
    ('Dynamics', 'Channel-change trigger', f"{meta['channel_trigger_ratio']:.2f}", 'Maximum relative change before replanning'),
    ('Objective', 'Fairness weight', f"{meta['fairness_weight']:.2f}", r'Weight on $\sum_k\log(R_k+10^{-6})$'),
    ('Objective', 'Outage penalty', f"{meta['outage_penalty']:.0f} per user", 'Applied identically to all methods'),
    ('Objective', 'Graph-change penalty', f"{meta['reconfiguration_penalty']:.2f}", 'Reconfiguration-aware utility'),
    ('SLM', 'Embedding, heads, layers, FF width', '64, 4, 2, 256', 'Causal structured transformer'),
    ('SLM', 'Parameters', f"{meta['slm_parameters']:,}", 'Directed graph planner'),
    ('Training', 'States and split', '3,000 and 70/15/15', '2,100/450/450 samples'),
    ('Training', 'Optimizer', 'AdamW', 'SLM / Attn-SIC / Fitted-Q'),
    ('Training', 'Learning rates', r'$2\!\times\!10^{-3}$ / $10^{-3}$ / $8\!\times\!10^{-4}$', 'SLM / attention / fitted-Q'),
    ('Training', 'Batch and epochs', f"128 and {actual_epochs}", 'Best validation checkpoint retained'),
    ('Evaluation', 'Ranked candidate budget', f"Top {meta['top_m']}", 'Repair only after candidate screening'),
    ('Evaluation', 'Default dynamic run', '6 seeds x 160 slots', '960 slots per method'),
    ('Evaluation', 'Static sweeps', '100 common states', 'Per operating point'),
    ('Evaluation', 'Shock and mobility sweeps', '6 seeds x 160 slots', 'Per point, five points per sweep'),
    ('Hardware', 'Execution platform', '5 CPU vCPUs, 5.9 GiB RAM', 'No GPU used'),
]
tex = [r'\begin{table*}[t]',
       r'\caption{Simulation, optimization, learning, and evaluation parameters used by the released SCA implementation. Every value is read from the code or stored run metadata.}',
       r'\label{tab:hyperparameters}', r'\centering', r'\scriptsize',
       r'\setlength{\tabcolsep}{3.7pt}',
       r'\begin{tabularx}{\textwidth}{@{}ll l X@{}}', r'\toprule',
       r'Category & Parameter & Value & Role or unit \\', r'\midrule']
last = None
for cat, par, val, role in rows:
    cat_out = esc(cat) if cat != last else ''
    tex.append(f'{cat_out} & {esc(par)} & {val} & {role} \\\\')
    last = cat
tex += [r'\bottomrule', r'\end{tabularx}', r'\end{table*}']
(TABLES / 'Table_I_Hyperparameters.tex').write_text('\n'.join(tex) + '\n')
pd.DataFrame(rows, columns=['Category','Parameter','Value','Role or unit']).to_csv(TABLES / 'Table_I_Hyperparameters.csv', index=False)

# Main end-to-end comparison.
a = pd.read_csv(RES / 'aggregate_performance.csv').set_index('method')
order = ['SCOPE-NOMA','Direct-SLM','Attn-SIC','Fitted-Q','CDP-SCA','Random-SCA','OMA-SWIPT','Exhaustive-SCA']
labels = {
    'SCOPE-NOMA': r'\textbf{SCOPE-NOMA}',
    'Direct-SLM': 'Direct-SLM', 'Attn-SIC': 'Attn-SIC', 'Fitted-Q': 'Fitted-Q',
    'CDP-SCA': 'CDP-SCA', 'Random-SCA': 'Random-SCA', 'OMA-SWIPT': 'OMA-SWIPT',
    'Exhaustive-SCA': 'Exhaustive-SCA',
}
tex = [r'\begin{table*}[t]',
       r'\caption{Default dynamic performance over six independent 160-slot trajectories. The exhaustive method uses the same fixed-graph SCA solver and serves as a non-deployable reference. Planner latency excludes construction of the shared pair-cost table.}',
       r'\label{tab:default_results}', r'\centering', r'\scriptsize',
       r'\setlength{\tabcolsep}{2.5pt}', r'\resizebox{\textwidth}{!}{%',
       r'\begin{tabular}{@{}lrrrrrrrrrrr@{}}', r'\toprule',
       r'Method & Utility & Ret. (\%) & Rate & Energy & Out. (\%) & Change (\%) & Invoke (\%) & Repair (\%) & SCA iter. & SCA conv. (\%) & P95 (ms) \\',
       r'\midrule']
for m in order:
    z = a.loc[m]
    vals = [
        f'{z.utility:.3f}', f'{100*z.utility_retention:.2f}', f'{z.sum_rate:.3f}',
        f'{z.harvested_energy:.3f}', f'{100*z.outage:.2f}',
        f'{100*z.reconfiguration_rate:.2f}', f'{100*z.invocation_rate:.2f}',
        f'{100*z.repair_rate:.2f}', f'{z.mean_sca_iterations:.2f}',
        f'{100*z.sca_converged_fraction:.2f}', f'{z.p95_latency_ms:.3f}',
    ]
    if m == 'SCOPE-NOMA':
        for idx in (0,1,4):
            vals[idx] = r'\textbf{' + vals[idx] + '}'
    tex.append(labels[m] + ' & ' + ' & '.join(vals) + r' \\')
    if m == 'OMA-SWIPT':
        tex.append(r'\midrule')
tex += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
(TABLES / 'Table_II_Performance.tex').write_text('\n'.join(tex) + '\n')
a.loc[order].reset_index().to_csv(TABLES / 'Table_II_Performance.csv', index=False)

# Compact solver validation table.
solver_rows = [
    ('Feasible / attempted directed-pair cases', f"{int(sca['feasible_orientation_cases'])} / {int(sca['attempted_orientation_cases'])}"),
    ('Mean / median / P95 SCA iterations', f"{sca['mean_sca_iterations']:.2f} / {sca['median_sca_iterations']:.0f} / {sca['p95_sca_iterations']:.0f}"),
    ('Converged within tolerance', f"{100*sca['converged_within_tolerance_fraction']:.2f}\\%"),
    ('Mean / max JIT-reference utility difference', f"{sca['mean_abs_jit_vs_reference_utility_diff']:.2e} / {sca['max_abs_jit_vs_reference_utility_diff']:.2e}"),
    ('Median / P95 28-pair SCA table time', f"{sca['median_pair_table_ms']:.3f} / {sca['p95_pair_table_ms']:.3f} ms"),
    ('Dense-scan validation cases', f"{int(sca['dense_scan_cases'])}"),
    ('Mean / P95 / max gap to 2,001-point scan', f"{100*sca['mean_relative_gap_to_2001_point_dense_scan']:.4f}\\% / {100*sca['p95_relative_gap_to_2001_point_dense_scan']:.4f}\\% / {100*sca['max_relative_gap_to_2001_point_dense_scan']:.4f}\\%"),
]
tex = [r'\begin{table}[t]',
       r'\caption{Independent numerical checks for the fixed-directed-SIC SCA solver.}',
       r'\label{tab:sca_validation}', r'\centering', r'\scriptsize',
       r'\setlength{\tabcolsep}{3.5pt}',
       r'\begin{tabular}{@{}lr@{}}', r'\toprule', r'Check & Result \\', r'\midrule']
for k,v in solver_rows:
    tex.append(f'{k} & {v} \\\\')
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(TABLES / 'Table_III_SCA_Validation.tex').write_text('\n'.join(tex) + '\n')
pd.DataFrame(solver_rows, columns=['Check','Result']).to_csv(TABLES / 'Table_III_SCA_Validation.csv', index=False)

# Machine-readable report values.
d = pd.read_csv(RES / 'dynamic_default_raw.csv')
s = d[(d.method == 'SCOPE-NOMA') & (d.invoked == 1)]
summary = {
    'scope_invoked_median_ms': float(s.latency_ms.median()),
    'scope_invoked_p95_ms': float(s.latency_ms.quantile(0.95)),
    'scope_repair_all_slots': float(d[d.method == 'SCOPE-NOMA'].repaired.mean()),
    'scope_repair_invoked_slots': float(s.repaired.mean()),
    'slm_top1': float(meta['top1']), 'slm_top3': float(meta['top3']),
    'slm_top5': float(meta['top5']), 'slm_top10': float(meta['top10']),
    'slm_orientation_accuracy': float(train['test_metrics']['slm_orientation_accuracy']),
}
(RES / 'report_summary.json').write_text(json.dumps(summary, indent=2))
print('Updated Tables I-IV and report_summary.json')


# Compact architecture ablation on the exact default trajectories.
ab = pd.read_csv(RES / 'ablation_summary.csv').set_index('variant')
ab_order = ['Full SCOPE','No trigger','No repair','Top-1 only']
ab_labels = {'Full SCOPE': r'\textbf{Full SCOPE-NOMA}', 'No trigger':'No trigger', 'No repair':'No repair', 'Top-1 only':'Top-1 only'}
tex = [r'\begin{table}[t]',
       r'\caption{Ablation on the same 960 default dynamic slots.}',
       r'\label{tab:ablation}', r'\centering', r'\scriptsize',
       r'\resizebox{\columnwidth}{!}{%',
       r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
       r'Variant & Utility & Rate & Out. (\%) & Change (\%) & Invoke (\%) & Repair (\%) \\', r'\midrule']
for m in ab_order:
    z=ab.loc[m]
    vals=[f'{z.utility:.3f}',f'{z.sum_rate:.3f}',f'{100*z.outage:.2f}',f'{100*z.reconfiguration_rate:.2f}',f'{100*z.invocation_rate:.2f}',f'{100*z.repair_rate:.2f}']
    if m=='Full SCOPE':
        vals[0]=r'\textbf{'+vals[0]+'}'
        vals[2]=r'\textbf{'+vals[2]+'}'
    tex.append(ab_labels[m]+' & '+' & '.join(vals)+r' \\')
tex += [r'\bottomrule',r'\end{tabular}}',r'\end{table}']
(TABLES / 'Table_IV_Ablation.tex').write_text('\n'.join(tex)+'\n')
ab.loc[ab_order].reset_index().to_csv(TABLES / 'Table_IV_Ablation.csv',index=False)
