import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

L_VALUES = [4, 8, 16, 32, 64, 128, 256, 512]
N_PAIRS  = 10000
SEED     = 42
BASE     = '/media/8TB-2/sai_pucs'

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

def vectorized_jprod(A, B):
    dots   = np.einsum('ij,ij->i', A, B)
    denoms = A.sum(1) + B.sum(1) - dots
    return np.divide(dots, denoms, out=np.zeros_like(dots), where=denoms>0)

def compute_dataset(vectors, dim, name, hash_files):
    print(f"\n{name}...", flush=True)
    
    # Load base hashes first to know exact supported dataset size
    base_hashes = np.load(hash_files[128])
    n_items = min(len(vectors), len(base_hashes))
    
    rng   = np.random.default_rng(SEED)
    idx_a = rng.integers(0, n_items, N_PAIRS)
    idx_b = rng.integers(0, n_items, N_PAIRS)
    idx_b[idx_a==idx_b] = (idx_b[idx_a==idx_b]+1) % n_items

    print(f"  Computing Jprod on {n_items} vectors...", flush=True)
    true_sims = vectorized_jprod(vectors[idx_a], vectors[idx_b])
    print(f"  Mean={true_sims.mean():.4f} Max={true_sims.max():.4f}", flush=True)

    maes, corrs = [], []
    for L in L_VALUES:
        if L in hash_files:
            hashes = np.load(hash_files[L])
        else:
            hashes = base_hashes[:, :L]

        hA = hashes[idx_a]
        hB = hashes[idx_b]
        
        estimated = (hA == hB).mean(axis=1)

        mae  = float(np.abs(estimated - true_sims).mean())
        corr = float(np.corrcoef(true_sims, estimated)[0,1])
        print(f"  L={L}: MAE={mae:.4f} r={corr:.4f}", flush=True)
        maes.append(mae)
        corrs.append(corr)

    return maes, corrs

# DeepLab
print("Loading DeepLab...")
vecs_dl, dim_dl = load_vectors('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt')
mae_dl, corr_dl = compute_dataset(vecs_dl, dim_dl, "DeepLab", {
    128: f'{BASE}/deeplab_hashes_128_fixed.npy',
    256: f'{BASE}/deeplab_hashes_256_fixed.npy',
    512: f'{BASE}/deeplab_hashes_512_fixed.npy',
})

# ChEMBL Binary
print("\nLoading ChEMBL Binary...")
vecs_bi, dim_bi = load_vectors(f'{BASE}/chembl_ecfp4_vectors.txt')
mae_bi, corr_bi = compute_dataset(vecs_bi, dim_bi, "ChEMBL Binary", {
    128: f'{BASE}/chembl_binary_hashes_128.npy',
    256: f'{BASE}/chembl_binary_hashes_256.npy',
    512: f'{BASE}/chembl_binary_hashes_512.npy',
})

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Subplot 1: MAE
ax = axes[0]
ax.plot(L_VALUES, mae_dl, 'b-o', label='DeepLab 8x8', linewidth=2, markersize=8)
ax.plot(L_VALUES, mae_bi, 'r-o', label='ChEMBL Binary ECFP4', linewidth=2, markersize=8)
ax.set_xscale('log', base=2)
ax.set_xticks(L_VALUES)
ax.set_xticklabels([f'$2^{{{int(np.log2(l))}}}$' for l in L_VALUES])
ax.set_xlabel('Signature Length (L)', fontsize=12)
ax.set_ylabel('MAE', fontsize=12)
ax.set_title('PUCS Estimation Error (MAE)', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(alpha=0.3)

# Subplot 2: Correlation
ax = axes[1]
ax.plot(L_VALUES, corr_dl, 'b-o', label='DeepLab 8x8', linewidth=2, markersize=8)
ax.plot(L_VALUES, corr_bi, 'r-o', label='ChEMBL Binary ECFP4', linewidth=2, markersize=8)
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
print(f"\nSaved to {out}", flush=True)
