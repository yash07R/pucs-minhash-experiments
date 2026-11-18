import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L_VALUES = [128, 256, 512]
BASE = '/media/8TB-2/sai_pucs'

datasets = {
    'DeepLab 8x8': {
        'color': 'blue',
        'files': {l: f'{BASE}/results/deeplab/recall/deeplab_recall_L{l}.npz'
                  for l in L_VALUES},
        'k_values': [1, 10, 100],
    },
    'ChEMBL Binary ECFP4': {
        'color': 'red',
        'files': {l: f'{BASE}/results/chembl_binary/recall/chembl_binary_recall_L{l}.npz'
                  for l in L_VALUES},
        'k_values': [1, 10, 100],
    },
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax_i, k in enumerate([1, 10, 100]):
    ax = axes[ax_i]
    for name, ds in datasets.items():
        recalls = []
        for l in L_VALUES:
            try:
                data = np.load(ds['files'][l])
                recalls.append(float(data[f'recalls_{k}'].mean()))
            except:
                recalls.append(0.0)
        ax.plot(L_VALUES, recalls, 'o-', color=ds['color'],
               label=name, linewidth=2, markersize=8)
    ax.set_xlabel('Signature Length (L)', fontsize=12)
    ax.set_ylabel(f'Recall@{k}', fontsize=12)
    ax.set_title(f'Recall@{k} vs Signature Length', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)

plt.tight_layout()
out = f'{BASE}/results/recall_vs_hashes_final.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved to {out}")
