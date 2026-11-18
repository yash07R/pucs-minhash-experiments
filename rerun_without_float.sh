#!/bin/bash
# ============================================================
# RERUN ALL PLOTS WITHOUT FLOAT - Only DeepLab + ChEMBL Binary
# ============================================================
BASE="/media/8TB-2/sai_pucs"

# ---- SCRIPT 1: MAE vs L (DeepLab + Binary only) ----
cat << 'PYEOF' > $BASE/run_mae_vs_l_v2.py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import multiprocessing as mp
import sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

L_VALUES = [4, 8, 16, 32, 64, 128, 256, 512]
N_PAIRS  = 10000
SEED     = 42

def load_vectors(filepath, max_rows=None):
    vectors = []
    with open(filepath) as f:
        h = f.readline().split()
        nr, nd = int(h[0]), int(h[1])
        limit = min(nr, max_rows) if max_rows else nr
        for _ in range(limit):
            p = f.readline().split()
            vectors.append(np.array(p[1:], dtype=np.float32))
    return np.stack(vectors), nd

def jprod(a, b):
    dot = np.dot(a, b)
    denom = a.sum() + b.sum() - dot
    return float(dot/denom) if denom > 0 else 0.0

def compute_mae_chunk(args):
    n_hashes, vectors, idx_a, idx_b, true_sims, dim = args
    hasher = PUCSHasher(num_coordinates=dim, num_hash_functions=n_hashes,
                        max_arrivals=100, seed=SEED)
    estimated = []
    for i in range(len(idx_a)):
        hA = hasher.compute_all_hashes(vectors[idx_a[i]], f"A_{i}")
        hB = hasher.compute_all_hashes(vectors[idx_b[i]], f"B_{i}")
        estimated.append(sum(1 for a,b in zip(hA,hB) if a==b)/n_hashes)
    estimated = np.array(estimated)
    mae  = float(np.abs(estimated - true_sims).mean())
    corr = float(np.corrcoef(true_sims, estimated)[0,1])
    print(f"  L={n_hashes}: MAE={mae:.4f} r={corr:.4f}", flush=True)
    return n_hashes, mae, corr

def compute_dataset(vectors, dim, name):
    print(f"\n{name}...")
    rng   = np.random.default_rng(SEED)
    n     = len(vectors)
    idx_a = rng.integers(0, n, N_PAIRS)
    idx_b = rng.integers(0, n, N_PAIRS)
    idx_b[idx_a==idx_b] = (idx_b[idx_a==idx_b]+1)%n
    true_sims = np.array([jprod(vectors[idx_a[i]], vectors[idx_b[i]])
                          for i in range(N_PAIRS)])
    args = [(L, vectors, idx_a, idx_b, true_sims, dim) for L in L_VALUES]
    with mp.Pool(processes=len(L_VALUES)) as pool:
        results = pool.map(compute_mae_chunk, args)
    results.sort(key=lambda x: x[0])
    return [r[1] for r in results], [r[2] for r in results]

BASE = '/media/8TB-2/sai_pucs'

print("Loading DeepLab...")
vecs_dl, dim_dl = load_vectors('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt')
mae_dl, corr_dl = compute_dataset(vecs_dl, dim_dl, "DeepLab")

print("Loading ChEMBL Binary...")
vecs_bi, dim_bi = load_vectors(f'{BASE}/chembl_ecfp4_vectors.txt')
mae_bi, corr_bi = compute_dataset(vecs_bi, dim_bi, "ChEMBL Binary")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
ax.plot(L_VALUES, mae_dl, 'b-o', label='DeepLab 8x8', linewidth=2)
ax.plot(L_VALUES, mae_bi, 'r-o', label='ChEMBL Binary ECFP4', linewidth=2)
ax.set_xscale('log', base=2)
ax.set_xticks(L_VALUES)
ax.set_xticklabels([f'$2^{{{int(np.log2(l))}}}$' for l in L_VALUES])
ax.set_xlabel('Signature Length (L)', fontsize=12)
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('PUCS Estimation Error (MAE)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(L_VALUES, corr_dl, 'b-o', label='DeepLab 8x8', linewidth=2)
ax.plot(L_VALUES, corr_bi, 'r-o', label='ChEMBL Binary ECFP4', linewidth=2)
ax.set_xscale('log', base=2)
ax.set_xticks(L_VALUES)
ax.set_xticklabels([f'$2^{{{int(np.log2(l))}}}$' for l in L_VALUES])
ax.set_xlabel('Signature Length (L)', fontsize=12)
ax.set_ylabel('Correlation', fontsize=12)
ax.set_title('PUCS Correlation', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
ax.set_ylim(0.5, 1.0)

plt.tight_layout()
out = f'{BASE}/results/mae_vs_l_final.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved to {out}")
PYEOF

# ---- SCRIPT 2: Recall vs Hashes (DeepLab + Binary only) ----
cat << 'PYEOF' > $BASE/run_recall_vs_hashes_v2.py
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
PYEOF

# ---- SCRIPT 3: QPS vs Recall (DeepLab + Binary only) ----
cat << 'PYEOF' > $BASE/run_qps_v2.py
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
PYEOF

echo "All 3 scripts created!"
