from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent
root = out.parent / 'results'
summary = root / 'compress/summary'
df = pd.read_csv(summary / 'final_quality_cost.csv').set_index('system')
df['index_mb'] = df.index_mib * 1.048576
plt.rcParams.update({'font.family': 'Arial', 'font.size': 13, 'svg.fonttype': 'none',
                     'axes.spines.right': False, 'axes.spines.top': False})
accent = '#e6ecf4'
selected = ['fusion-0.75', 'fusion-ivf-fp32', 'fusion-ivf-int8']
labels = {
    'baseline': ('BM25 по тексту', 9, 0, 9, 0),
    'phrase': ('BM25', 9, 0, 9, 0),
    'minilm-exact': ('MiniLM', 9, 0, 9, 0),
    'e5-exact': ('E5', 8, 12, -20, 32),
    'e5-ivf-256-64': ('IVF 256/64', -9, 0, -20, -27),
    'fusion-0.75': ('Точный гибрид', -6, 20, -10, 19),
    'fp16': ('Векторы fp16', 0, -26, 10, 0),
    'int8': ('Векторы int8', 0, 18, -16, 22),
    'binary-int8-1000': ('Знаки + int8', -12, -15, 15, -20),
    'pca-256-l2': ('PCA 256', 9, 0, 9, 0),
    'e5-blocks-1024-82': ('IVF fp32', -10, 10, 16, -14),
    'e5-int8-blocks-1024-82': ('IVF int8', -6, -34, -15, -12),
    'int8-fusion-0.75': ('Гибрид int8', 10, 0, -8, 16),
    'fusion-ivf-fp32': ('Гибрид IVF fp32', -10, 8, -10, -14),
    'fusion-ivf-int8': ('Гибрид IVF int8', 9, -10, 12, -10),
    'e5-fp16-exact': ('Веса fp16', 6, -36, -25, 4)
}

def number(x, pos):
    return f'{x:.3f}'.replace('.', ',')


for i, (x, xlabel, name) in enumerate([('text_p95_ms', 'Задержка p95, мс', 'latency'),
                                      ('index_mb', 'Размер индекса, МБ', 'memory')]):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.15), sharex=True, height_ratios=[3, 1])
    fig.subplots_adjust(left=0.105, right=0.985, top=0.99, bottom=0.15, hspace=0.10)
    axes[0].set(ylim=(0.724, 0.781), yticks=[0.730, 0.740, 0.750, 0.760, 0.770])
    axes[0].tick_params(bottom=False)
    axes[0].spines['bottom'].set_visible(False)
    axes[1].set(ylim=(0.21, 0.6), yticks=[0.3, 0.5], xlabel=xlabel, xlim=(0, [180, 2300][i]))
    fig.text(0.012, 0.59, 'nDCG@10', rotation=90, va='center')
    for ax in axes:
        ax.yaxis.set_major_formatter(number)
    for system, row in df.iterrows():
        label, *offsets = labels[system]
        dx, dy = offsets[2 * i:2 * i + 2]
        best = system in selected
        point = row[x], row['nDCG@10']
        ax = axes[int(point[1] < 0.6)]
        ax.scatter(*point, s=90 if best else 28, color=accent if best else '#555', edgecolor='black', zorder=3)
        ax.annotate(label, point, (dx, dy), textcoords='offset points', ha='left' if dx >= 0 else 'right',
                    va='center', weight='bold' if best else 'normal', arrowprops=dict(arrowstyle='-', color='0.5'))
    fig.savefig(out / f'{name}.svg', metadata={'Date': None})

plt.rcParams['font.size'] = 14
layers = pd.read_csv(summary / 'layers_ndcg.csv')
fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
for method, label, style, fill in [('raw', 'Исходные', 'o-', '#222'), ('remove_5', 'Без 5 компонент', 's--', accent)]:
    rows = layers[layers['transform'] == method]
    ax.plot(rows.layer, rows['nDCG@10'], style, color='#333', label=label, lw=2, ms=9, mfc=fill)
ax.set(xticks=rows.layer, xlabel='Последний слой E5', ylabel='nDCG@10 на train', ylim=(0, 1))
ax.yaxis.set_major_formatter(number)
ax.legend(frameon=False, loc='upper left', fontsize=14)
fig.savefig(out / 'layers.svg')
