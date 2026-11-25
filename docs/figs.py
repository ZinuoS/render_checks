import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
# Fig 1: direction
fig, ax = plt.subplots(figsize=(3.3, 1.9))
lab = ["organisers' volume", "our render,\nnormal flipped"]; fw = [0.774, 0.566]; rv = [0.572, 0.784]
x = [0, 1]; w = 0.34
ax.bar([i - w/2 for i in x], fw, w, label='read forward', color='#3b6ea5')
ax.bar([i + w/2 for i in x], rv, w, label='read in reverse', color='#c9822b')
for i in x:
    ax.text(i - w/2, fw[i] + 0.01, f'{fw[i]:.3f}', ha='center', fontsize=7); ax.text(i + w/2, rv[i] + 0.01, f'{rv[i]:.3f}', ha='center', fontsize=7)
ax.axhline(0.5, color='grey', lw=0.6, ls=':'); ax.set_ylim(0.4, 0.95); ax.set_xticks(x, lab); ax.set_ylabel('camera-truth AUC')
ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=2); fig.tight_layout(); fig.savefig('fig_direction.pdf')
# Fig 2: paired intervals (95 %)
rows = [("Window max ensemble, reader-v3 (E67)", 'L', -0.025, -0.040, -0.009),
        ("Window mean ensemble, reader-v3 (E67)", 'L', -0.003, -0.010, 0.005),
        ("Distilled 2.4 µm teacher (E68)", 'L', -0.008, -0.016, -0.000),
        ("Mesh snapped to sheet (E70)", 'C', 0.025, -0.018, 0.075),
        ("Volume centred on sheet (E73)", 'C', 0.069, 0.013, 0.131),
        ("Same centring, 0009B segment (E73b)", 'L', -0.061, -0.081, -0.044),
        ("Argus V3 vs reader-v3 (E74)", 'L', 0.0071, 0.0030, 0.0116),
        ("Argus V3, mean of 3 windows (E74)", 'L', 0.0001, -0.0021, 0.0024)]
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for i, (n, b, d, lo, hi) in enumerate(rows[::-1]):
    c = '#c9822b' if b == 'C' else '#3b6ea5'
    ax.plot([lo, hi], [i, i], color=c, lw=1.6); ax.plot(d, i, 'o', color=c, ms=3.5)
ax.axvline(0, color='grey', lw=0.6); ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=6.6)
ax.set_xlabel('paired difference in AUC, 95 % interval')
ax.plot([], [], color='#3b6ea5', label='0009B labels (segment held out)'); ax.plot([], [], color='#c9822b', label='0343P camera truth (in-sample)')
ax.legend(frameon=False, fontsize=6.4, loc='lower center', bbox_to_anchor=(0.3, 1.0), ncol=1); fig.tight_layout(); fig.savefig('fig_intervals.pdf')
