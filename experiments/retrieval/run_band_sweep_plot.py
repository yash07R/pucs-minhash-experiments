import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'

files = {
    'ChEMBL Binary': '/media/8TB-2/sai_pucs/results/band_sweep_ChEMBL_Binary.npz',
    'ChEMBL Float': '/media/8TB-2/sai_pucs/results/band_sweep_ChEMBL_Float.npz',
    'DeepLab': '/media/8TB-2/sai_pucs/results/band_sweep_DeepLab.npz',
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

for col, (name, path) in enumerate(files.items()):
    data = np.load(path, allow_pickle=True)['results']
    b_vals = [d['b'] for d in data]
    r10 = [d['recall_10'] for d in data]
    r100 = [d['recall_100'] for d in data]
    qtimes = [d['mean_query_ms'] for d in data]

    # Top row: Recall vs b
    ax = axes[0, col]
    ax.plot(b_vals, r10, 'o-', color='#21918c', label='Recall@10', linewidth=2, markersize=6)
    ax.plot(b_vals, r100, 's-', color='#440154', label='Recall@100', linewidth=2, markersize=6)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('Number of Bands (b)')
    if col == 0:
        ax.set_ylabel('Recall')
    ax.set_title(name)
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_ylim(-0.05, 1.05)

    # Bottom row: Query time vs b
    ax2 = axes[1, col]
    ax2.plot(b_vals, qtimes, 'o-', color='#fde725' if col!=2 else '#d4a017',
              linewidth=2, markersize=6, markeredgecolor='black', markeredgewidth=0.5)
    ax2.set_xscale('log', base=2)
    ax2.set_yscale('log')
    ax2.set_xlabel('Number of Bands (b)')
    if col == 0:
        ax2.set_ylabel('Query Time (ms)')
    ax2.grid(True, alpha=0.25, linestyle='--', which='both')

plt.tight_layout()
plt.savefig('/media/8TB-2/sai_pucs/results/band_sweep_all_datasets.png', dpi=300, bbox_inches='tight')
print("Saved to /media/8TB-2/sai_pucs/results/band_sweep_all_datasets.png")
