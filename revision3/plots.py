"""Draw the third-revision heatmaps, training diagnostics and validation curves."""
import sys, os, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
root = Path(__file__).resolve().parent
output = Path(os.environ.get('WAVE_OUTPUT', root.parent / 'output'))
out = output / 'figures'
out.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(root.parent / 'code/figures'))
import figure_style as style
import figure_data as data

def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(fig, key):
    fig.savefig(out / (key + '.png'), dpi=int(os.environ.get('WAVE_DPI', '300')), bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)

def diag():
    c = read_csv(root / 'direct_curves.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.1))
    x = np.arange(250, 16001, 250)
    colors = ['#00598b', '#ac3967', '#228965', '#c4681d', '#73589c', '#59452e', '#268fb0']
    for j, (ax, keys) in enumerate(zip(axes[0], [('main', 'equal_mean_7'), ('loss1_3', 'mean_L1_L3')])):
        for idx, (arch, lbl) in enumerate([('dlinear', 'DLinear'), ('itrans', 'iTransformer'), ('patchtst', 'PatchTST')]):
            arr = [row for row in c if row['arch'] == arch and row['variant'] == keys[0]]
            assert [int(row['step']) for row in arr] == list(x)
            y = np.array([float(row[keys[1]]) for row in arr])
            ax.plot(x, y, color=colors[idx + 4], lw=1.65, ls='--', label=lbl)
            for stop in [32, 64]:
                k = np.argmin(y[:stop])
                ax.plot(x[k], y[k], 'o', mec=colors[idx + 4], mfc='white' if stop == 32 else colors[idx + 4], ms=6)
        ax.set_yscale('log')
        from matplotlib.ticker import FixedLocator, ScalarFormatter, NullLocator
        ax.yaxis.set_major_locator(FixedLocator([10, 12, 15, 20, 25, 30, 40] if not j else [2, 3, 4, 6, 10, 15, 25, 35]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(['(a) Direct, seven leads', '(b) Direct, 1 and 3 h'][j], fontsize=15)
        ax.set_ylabel('Mean circular MAE (°, log scale)', fontsize=12)
    return (fig, axes, colors)
C = read_csv(root / 'R4/curves.csv')
T = read_csv(root / 'R4/training.csv')
M = read_csv(output / 'revision3/means.csv')
A = dict(tcn='TCN', bilstm='BiLSTM', gru='GRU', lstm='LSTM', dlinear='DLinear', itrans='iTransformer', patchtst='PatchTST')

def diagnostics():
    fig, axes, colors = diag()
    fig.set_size_inches(12.4, 8.3)
    ax, st = axes[1]
    for i, (name, label) in enumerate(A.items()):
        x = np.arange(250, 32001, 250)
        traces = [np.minimum.accumulate([float(row['validation']) for row in C if row['id'] == name + '__s' + str(sd)]) for sd in range(42, 45)]
        vals = np.array([np.pad(t, (0, 128 - len(t)), mode='edge') for t in traces])
        assert vals.shape == (3, 128)
        for sd in range(42, 45):
            chosen = next((t for t in T if t['id'] == name + '__s' + str(sd)))
            assert round(vals[sd - 42, -1], 6) == round(float(chosen['final_validation']), 6)
            vals[sd - 42, int(chosen['best_step']) // 250 - 1:] = float(chosen['final_validation'])
        ax.plot(x, vals.mean(axis=0), color=colors[i], linestyle='-' if i < 4 else '--', label=label, lw=1.65)
        for seed in range(42, 45):
            row = next((y for y in T if y['id'] == name + '__s' + str(seed)))
            y = i + (seed - 43) * 0.245
            l, h = (int(row['best_step']), int(row['steps']))
            st.plot([l, h], [y, y], c=colors[i], lw=1.6)
            if h == 32000:
                st.plot(h, y, 'D', c='#c44229', ms=6)
            else:
                st.plot(l, y, 'o', c=colors[i], ms=5)
                st.plot(h, y, 'o', mfc='white', mec=colors[i], ms=5)
    st.set_yticks(range(7), A.values())
    st.set_ylim(6.6, -0.6)
    st.set_xlim(12000, 32500)
    st.set_xticks(range(12000, 32001, 4000))
    st.set_title('(d) Best and stopping steps by seed', fontsize=15)
    st.legend(handles=[Line2D([], [], marker=m, ls='', mec=c, mfc=f, label=l, ms=6) for m, c, f, l in [('o', '#27405a', '#27405a', 'Best'), ('o', '#27405a', 'white', 'Early stop'), ('D', '#c44229', '#c44229', 'Best at limit')]], loc='lower center', bbox_to_anchor=(0.49, -0.4), ncol=3, frameon=False, fontsize=11, columnspacing=1)
    ax.set_title('(c) Persistence residuals, best scores to date', fontsize=15)
    ax.set_ylabel('Mean circular MAE, three leads (°)', fontsize=12)
    ax.legend(ncol=2, fontsize=10, loc='upper right', frameon=False, columnspacing=0.8)
    ax.set_ylim(2.48, 3.65)
    for j, a in enumerate(axes.flat):
        if j < 2:
            a.set_xticks(range(0, 16001, 4000))
            a.set_xlim(0, 16250)
            a.axvline(8000, c='grey', ls=':', lw=1)
        if j == 3:
            a.axvline(16000, c='grey', ls=':', lw=1)
        if j == 2:
            a.set_xticks(range(4000, 32001, 4000))
            a.set_xlim(4000, 32250)
            a.axvline(16000, c='grey', ls=':', lw=1)
        a.set_xlabel('Training step', fontsize=12)
        a.grid(alpha=0.2, axis='x' if j == 3 else 'both')
        a.tick_params(labelsize=11)
    axes[0, 0].legend(fontsize=10, frameon=False)
    fig.subplots_adjust(wspace=0.32, hspace=0.42)
    save(fig, 'Fig08_training')

def heat():
    LEADS = list(data.LEADS)
    labels = [name for _, name in style.ARCHES]
    v = []
    stars = []
    for L in LEADS:
        compare = data.sr if L < 120 else data.ls
        v.append([float(compare(L, a)['difference_deg']) for a in labels] + [float(data.cl(L, r)['difference_deg']) for r in ('persistence', 'AR(24), lags 0–23')])
        stars.append([L >= 120 and all((data.signif(compare(L, a, k)) for k in (7, 14, 28))) for a in labels] + [False, False])
    a1 = [[-float(next((row for row in M if row['arch'] == a and int(row['lead']) == L))['gap']) for a in A] for L in [1, 3, 6]]
    fig, axs = plt.subplots(2, 1, figsize=(12.2, 10.2), gridspec_kw={'height_ratios': [3, 14], 'hspace': 0.34})
    for j, (ax, mat, lab, yt, title, scale) in enumerate(zip(axs, [a1, v], [list(A.values()), labels + ['Persistence', 'AR(24)']], [LEADS[:3], LEADS], ['(a) Persistence residuals with a common early-stopping rule', '(b) Fixed-budget short leads, shared-M0 long leads and classical baselines'], [1.2, 3])):
        im = ax.imshow(mat, cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale), aspect='auto')
        for (i, k), val in np.ndenumerate(mat):
            dec = 3 if not j or 0 < abs(val) < 0.005 else 2
            ax.text(k, i, f'{val:.{dec}f}' + ('*' if not j and sig[yt[i], list(A)[k]] or (j and stars[i][k]) else ''), ha='center', va='center', fontsize=13, color='white' if abs(val) > 0.58 * scale else '#111111')
        ax.set_xticks(range(len(lab)), lab, rotation=26 if j else 0, ha='right' if j else 'center', rotation_mode='anchor')
        ax.set_yticks(range(len(yt)), style.lead_labels(yt))
        ax.tick_params(labelsize=12)
        ax.set_title(title, fontsize=16, pad=11)
        if j:
            ax.axhline(6.5, c='#273752', lw=1.25)
            ax.axvline(9.5, c='#273752', lw=1.25)
        bar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.018, aspect=6 if not j else 22, extend='both', ticks=[-scale, 0, scale] if not j else range(-3, 4))
        bar.set_label('Difference (°)', fontsize=12)
    save(fig, 'Fig08')
stats = read_csv(output / 'revision3/short_stats.csv')
sig = {(L, a): sum((float(row['holm_p']) < 0.05 for row in stats if row['family'] == 'proposed_minus_final' and int(row['lead_h']) == L and (row['group'] == a))) == 3 for L in (1, 3, 6) for a in A}
style.theme()
diagnostics()
heat()

def read(name):
    calculated = output / 'revision3/long' / name
    return read_csv(calculated if os.environ.get('WAVE_REFIT') == '1' else root / 'reference' / name)
ink = '#14374b'
blue = '#206795'
green = '#08796b'
red = '#ba4b1f'
g = '#d7e2e7'
for lang in ['en']:

    def tt(a, b):
        return a if lang == 'zh' else b
    plt.rcParams.update({'font.family': ['Times New Roman', 'DejaVu Serif'], 'font.size': 10, 'axes.labelcolor': ink, 'text.color': ink, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': g, 'axes.titleweight': 'bold', 'xtick.color': ink, 'ytick.color': ink, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(9.1, 11.8))
    fig.text(0.071, 0.956, 'Regularisation across seven long lead times', fontsize=19, weight='bold')
    fig.text(0.071, 0.928, 'Excess circular MAE (°) above the 2024 grid minimum. Each panel has its own scale. Diamonds mark selected values.', fontsize=10)
    leads = [120, 168, 240, 360, 540, 720, 4320]
    for j, reg in enumerate(['scs', 'west']):
        x0 = 0.107 + 0.469 * j
        src = read(reg + '_validation_curve.csv')
        fig.text(x0, 0.89, ['South China Sea', 'US West Coast'][j], fontsize=13, color=[blue, green][j], weight='bold')
        for i, L in enumerate(leads):
            ax = fig.add_axes([x0, 0.81 - 0.074 * i, 0.38, 0.057])
            rows = [x for x in src if x['original_grid'] == '1' and int(x['lead_h']) == L]
            v = np.array([float(r['gap_from_original']) for r in rows])
            z = np.array([float(r['penalty']) for r in rows])
            best = int(np.argmin(v))
            assert rows[best]['selected'] == '1'
            ax.set_xscale('log')
            ax.set_xlim(0.19, 6800)
            top = max(v)
            ax.set_ylim(-0.14 * top, top * 1.15)
            ax.set_yticks([0, top], ['0', f'{top:.2g}'])
            ax.set_xticks([0.25, 0.5, 2, 10, 50, 200, 1000, 5000], ['0.25', '0.5', '2', '10', '50', '200', '1000', '5000'] if i == 6 else [])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.grid(axis='both', color=g, alpha=0.65, linewidth=0.6)
            ax.tick_params(length=0, labelsize=8.2, pad=3)
            ax.plot(z, v, 'o-', ms=4, lw=1.45, color=[blue, green][j])
            ax.plot(z[best], v[best], 'D', ms=6, color=red, markeredgecolor='white', markeredgewidth=0.55)
            lead = f'{L} h' if L != 4320 else '180 d'
            side = 0.12
            s = lead + '     λ = ' + f'{z[best]:g}'
            ax.text(side, 0.78 if j and i == 0 else 0.49, s, ha='left', va='center', transform=ax.transAxes, fontsize=9.5, weight='bold', bbox=dict(facecolor='white', edgecolor='none', alpha=0.93, pad=1))
    fig.text(0.07, 0.323, 'Logarithmic λ axis. The 180 d grid starts at 0.5 in the South China Sea. See Table 6(b) for the diagnostic points.', fontsize=9)
    fig.text(0.07, 0.279, 'Buoy comparison at 540 h', fontsize=15, weight='bold')
    z = read('buoy_long.csv')
    for k, arm in enumerate(['original', 'fixed50']):
        arr = [x for x in z if x['arm'] == arm and x['lead_h'] == '540']
        if not k:
            ax = fig.add_axes([0.109, 0.091, 0.832, 0.143])
            ax.axhline(0, color=ink, lw=0.8)
            ax.set_xticks(range(len(arr)), [('Pooled' if a['group'] == 'ALL' else a['group']) + '\n' + f"n = {int(a['n']):,}" for a in arr])
            ax.set_yticks([0, 0.2, 0.4, 0.6])
            ax.set_ylim(-0.018, 0.744)
            ax.grid(axis='y', color=g)
            ax.set_ylabel('MAE minus M0 (°)')
        c = [green, red][k]
        for i, r in enumerate(arr):
            v = float(r['vs_m0'])
            pos = i + (-0.16 if not k else 0.16)
            ax.plot(pos, v, ['o', 'D'][k], ms=6, color=c, label=['Selected  λ = 5000', 'Fixed  λ = 50'][k] if i == 0 else None)
            ax.text(pos, v + 0.04, f'{v:.3f}', ha='center', color=c, fontsize=9)
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1.03), ncol=2, frameon=False, handletextpad=0.3)
    fig.text(0.07, 0.024, 'Positive values indicate higher error than M0. Symbols show point estimates. The regional and lead-specific penalties coincide here.', fontsize=9)
    fig.savefig(out / 'Fig14_validation.png', dpi=int(os.environ.get('WAVE_DPI', '300')))
    plt.close(fig)
