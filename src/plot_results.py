from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)

METHODS = ['SCOPE-NOMA','Direct-SLM','Attn-SIC','Fitted-Q',
           'CDP-SCA','Random-SCA','OMA-SWIPT','Exhaustive-SCA']
CSI_METHODS = METHODS + ['SCOPE-NOMA-retrain', 'CDP-SCA-oracle']
MARKERS = ['o','s','^','v','D','P','X','*','h','v']
STYLES = ['-','--','-.',':','--','-.',':','-','-','--']

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 7.5,
    'axes.linewidth': 1.0,
})

def add_legend(ax, ncol=2, loc='best'):
    ax.legend(loc=loc, ncol=ncol, frameon=False, handlelength=2.0,
              columnspacing=0.65, labelspacing=0.26, borderaxespad=0.25)


def line_figure_with_std(df, x, y_mean, y_std, xlabel, ylabel, methods, legend_loc='best', percent=False):
    fig, ax = plt.subplots(figsize=(5.55, 4.25))
    for i, m in enumerate(methods):
        z = df[df.method == m].sort_values(x)
        if z.empty or y_mean not in z.columns:
            continue
        yy = z[y_mean].to_numpy() * (100.0 if percent else 1.0)
        yerr = None
        if y_std in z.columns:
            yerr = z[y_std].to_numpy() * (100.0 if percent else 1.0)
        lw = 2.55 if m in ('SCOPE-NOMA', 'SCOPE-NOMA-retrain') else (2.15 if m == 'Exhaustive-SCA' else 1.55)
        ms = 6.7 if m in ('SCOPE-NOMA', 'Exhaustive-SCA') else 5.2
        ax.errorbar(
            z[x], yy, yerr=yerr, marker=MARKERS[i % len(MARKERS)],
            linestyle=STYLES[i % len(STYLES)], linewidth=lw, markersize=ms, label=m, capsize=2.4,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=.25)
    add_legend(ax, ncol=2, loc=legend_loc)
    fig.tight_layout(pad=0.42)
    return fig


def line_figure(df, x, y, xlabel, ylabel, percent=False, legend_loc='best'):
    fig, ax = plt.subplots(figsize=(5.55, 4.25))
    for i, m in enumerate(METHODS):
        z = df[df.method == m].sort_values(x)
        if z.empty:
            continue
        yy = z[y].to_numpy() * (100.0 if percent else 1.0)
        lw = 2.55 if m == 'SCOPE-NOMA' else (2.15 if m == 'Exhaustive-SCA' else 1.55)
        ms = 6.7 if m in ('SCOPE-NOMA','Exhaustive-SCA') else 5.2
        ax.plot(z[x], yy, marker=MARKERS[i], linestyle=STYLES[i],
                linewidth=lw, markersize=ms, label=m)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=.25)
    add_legend(ax, ncol=2, loc=legend_loc)
    fig.tight_layout(pad=0.42)
    return fig


def save(fig, stem):
    fig.savefig(FIG / f'{stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.03)
    fig.savefig(FIG / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)

power = pd.read_csv(RES / 'sweep_power.csv')
energy = pd.read_csv(RES / 'sweep_energy.csv')
sic = pd.read_csv(RES / 'sweep_sic.csv')
shock = pd.read_csv(RES / 'plot_shock.csv')
mob = pd.read_csv(RES / 'plot_mobility.csv')
lat = pd.read_csv(RES / 'plot_latency.csv')
sca = pd.read_csv(RES / 'sca_convergence.csv')

save(line_figure(power, 'total_power', 'sum_rate',
                 'Total normalized transmit power', 'Sum rate (bit/s/Hz)'),
     'Figure_result_1')

# Rate is used here rather than harvested energy because the energy floor itself
# is the independent variable. This panel exposes the SWIPT information-energy tradeoff.
save(line_figure(energy, 'energy_scale', 'sum_rate',
                 'Energy-demand scaling factor', 'Sum rate (bit/s/Hz)'),
     'Figure_result_2')

save(line_figure(sic, 'residual_sic', 'outage',
                 'Residual SIC factor', 'Outage probability (%)', percent=True),
     'Figure_result_3')

save(line_figure(shock, 'shock_probability', 'utility',
                 'Channel-shock probability', 'Reconfiguration-aware utility'),
     'Figure_result_4')

fig, ax = plt.subplots(figsize=(5.55, 4.25))
series = [
    ('SCOPE-NOMA','invocation_rate','SCOPE invocation','o','-'),
    ('SCOPE-NOMA','reconfiguration_rate','SCOPE graph change','s','--'),
    ('Direct-SLM','reconfiguration_rate','Direct-SLM graph change','^','-.'),
    ('Attn-SIC','reconfiguration_rate','Attn-SIC graph change','D',':'),
    ('Fitted-Q','reconfiguration_rate','Fitted-Q graph change','P','--'),
]
for m, metric, label, marker, style in series:
    z = mob[mob.method == m].sort_values('ar_coefficient')
    ax.plot(z.ar_coefficient, 100.0*z[metric], marker=marker, linestyle=style,
            linewidth=2.05, markersize=5.8, label=label)
ax.set_xlabel('Channel AR coefficient')
ax.set_ylabel('Slot fraction (%)')
ax.grid(True, alpha=.25)
add_legend(ax, ncol=2, loc='best')
fig.tight_layout(pad=0.42)
save(fig, 'Figure_result_5')

fig, ax = plt.subplots(figsize=(5.55, 4.25))
z = lat.set_index('method').loc[METHODS].reset_index()
x = np.arange(len(METHODS))
w = .38
ax.bar(x-w/2, z.median_latency_ms, width=w, label='Median')
ax.bar(x+w/2, z.p95_latency_ms, width=w, label='95th percentile')
ax.set_xticks(x)
ax.set_xticklabels(['SCOPE','Direct','Attn','Fitted-Q','CDP','Random','OMA','Exhaustive'],
                   rotation=25, ha='right')
ax.set_ylabel('All-slot planner latency (ms)')
ax.grid(True, axis='y', alpha=.25)
add_legend(ax, ncol=1, loc='upper left')
fig.tight_layout(pad=0.42)
save(fig, 'Figure_result_6')

# SCA convergence. Values are plotted exactly as recorded. Percentage scaling
# improves readability while retaining zero-valued terminal gaps.
fig, ax = plt.subplots(figsize=(5.1, 3.75))
ax.plot(sca.iteration, 100.0*sca.mean_relative_gap, '-o', linewidth=2.25,
        markersize=5.5, label='Mean relative gap')
ax.plot(sca.iteration, 100.0*sca.p95_relative_gap, '--s', linewidth=2.0,
        markersize=5.0, label='95th-percentile gap')
ax.set_xlabel('SCA iteration')
ax.set_ylabel('Relative objective gap (%)')
ax.set_xticks(np.arange(1, int(sca.iteration.max())+1, 2))
ax.grid(True, alpha=.25)
add_legend(ax, ncol=1, loc='upper right')
fig.tight_layout(pad=0.42)
save(fig, 'Figure_result_7')

if (RES / 'plot_csi_error.csv').exists():
    csi_err = pd.read_csv(RES / 'plot_csi_error.csv')
    save(line_figure_with_std(
        csi_err, 'csi_error_std_db', 'utility_retention_mean', 'utility_retention_std',
        'CSI error standard deviation (dB)', 'Utility retention vs exhaustive oracle',
        CSI_METHODS,
    ), 'Figure_result_8')
    save(line_figure_with_std(
        csi_err, 'csi_error_std_db', 'outage_mean', 'outage_std',
        'CSI error standard deviation (dB)', 'Outage probability (%)',
        CSI_METHODS, percent=True,
    ), 'Figure_result_8b')

if (RES / 'plot_csi_staleness.csv').exists():
    csi_tau = pd.read_csv(RES / 'plot_csi_staleness.csv')
    save(line_figure_with_std(
        csi_tau, 'csi_staleness_slots', 'utility_retention_mean', 'utility_retention_std',
        'CSI staleness (slots)', 'Utility retention vs exhaustive oracle',
        CSI_METHODS,
    ), 'Figure_result_9')
    fig, ax = plt.subplots(figsize=(5.55, 4.25))
    for m, color_style in [('SCOPE-NOMA', ('-', 'o')), ('SCOPE-NOMA-retrain', ('-', 'h'))]:
        z = csi_tau[csi_tau.method == m].sort_values('csi_staleness_slots')
        if z.empty:
            continue
        y = z['reconfigured_mean'].to_numpy() * 100.0
        yerr = z['reconfigured_std'].to_numpy() * 100.0 if 'reconfigured_std' in z.columns else None
        ax.errorbar(z.csi_staleness_slots, y, yerr=yerr, linestyle=color_style[0],
                    marker=color_style[1], linewidth=2.2, markersize=5.8, label=f'{m} graph change')
    ax.set_xlabel('CSI staleness (slots)')
    ax.set_ylabel('Reconfiguration rate (%)')
    ax.grid(True, alpha=.25)
    add_legend(ax, ncol=1, loc='best')
    fig.tight_layout(pad=0.42)
    save(fig, 'Figure_result_9b')

print('Wrote publication figures (including CSI panels when plot CSVs exist).')
