import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = '/media/8TB-2/sai_pucs'

datasets = {
    'ChEMBL Binary ECFP4': {
        'color': 'blue', 'marker': 'o',
        'data': [
            (0.0055,0.0006,0.00),(0.0058,0.0006,0.00),
            (0.0067,0.0009,0.01),(0.0104,0.0014,0.01),
            (0.0542,0.0071,0.02),(0.3485,0.0724,0.04),
            (0.9401,0.7406,0.34),(0.9869,0.9935,28.77),
        ]
    },
    'DeepLab 8x8': {
        'color': 'orange', 'marker': '^',
        'data': [
            (0.0136,0.0106,0.00),(0.0270,0.0257,0.00),
            (0.0597,0.0576,0.01),(0.1440,0.1316,0.02),
            (0.3821,0.3159,0.10),(0.8311,0.7522,0.50),
            (0.9984,0.9939,2.44),(0.9998,1.0000,19.76),
        ]
    },
}

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for name, ds in datasets.items():
    r10  = [d[0] for d in ds['data']]
    r100 = [d[1] for d in ds['data']]
    qps  = [1000/d[2] if d[2]>0 else 1e6 for d in ds['data']]
    axes[0].plot(r10,  qps, 'o-', color=ds['color'], label=name, linewidth=2, markersize=6)
    axes[1].plot(r100, qps, 's-', color=ds['color'], label=name, linewidth=2, markersize=6)

for ax, title, xlabel in zip(axes,
    ['QPS vs Recall@10','QPS vs Recall@100'],
    ['Recall@10','Recall@100']):
    ax.set_yscale('log')
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Queries per Second (QPS)', fontsize=12)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, which='both')
    ax.set_xlim(-0.02, 1.02)

plt.tight_layout()
out = f'{BASE}/results/qps_vs_recall_final.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved to {out}")
