import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load_vectors(path, max_rows=None):
    vectors = []
    with open(path) as f:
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

def run_scatter(vectors_path, hash_files, gt_file,
                n_db, title, output_file, n_pairs=10000):
    print(f"\n{title}")
    vectors, nd = load_vectors(vectors_path, max_rows=n_db)
    gt = np.load(gt_file)
    gt_idx = gt['gt_indices']  # (n_queries, top_k)

    # Use neighbor-neighbor pairs: both are DB vectors → saved hashes work
    # For each query, take top-2 neighbors → high similarity pair
    idx_a, idx_b = [], []
    for qi in range(len(gt_idx)):
        for j in range(0, min(49, gt_idx.shape[1]-1)):
            if len(idx_a) >= n_pairs: break
            nb1 = int(gt_idx[qi, j])
            nb2 = int(gt_idx[qi, j+1])
            if nb1 < n_db and nb2 < n_db and nb1 != nb2:
                idx_a.append(nb1)
                idx_b.append(nb2)
        if len(idx_a) >= n_pairs: break

    idx_a = np.array(idx_a[:n_pairs])
    idx_b = np.array(idx_b[:n_pairs])

    print(f"Computing true Jprod for {len(idx_a)} pairs...")
    true_sims = np.array([jprod(vectors[idx_a[i]], vectors[idx_b[i]])
                          for i in range(len(idx_a))])
    print(f"Mean={true_sims.mean():.4f} Max={true_sims.max():.4f} Min={true_sims.min():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax_idx, n_hashes in enumerate(sorted(hash_files.keys())):
        print(f"Loading hashes L={n_hashes}...")
        hashes    = np.load(hash_files[n_hashes])
        hA        = hashes[idx_a]
        hB        = hashes[idx_b]
        estimated = (hA == hB).sum(axis=1) / n_hashes
        abs_error = np.abs(estimated - true_sims)
        corr = float(np.corrcoef(true_sims, estimated)[0,1])
        mae  = float(abs_error.mean())
        bias = float(np.mean(estimated - true_sims))
        print(f"L={n_hashes}: r={corr:.4f} MAE={mae:.4f}")

        ax = axes[ax_idx]
        sc = ax.scatter(true_sims, estimated, c=abs_error,
                       cmap='viridis', s=10, alpha=0.7)
        ax.plot([0,1],[0,1],'r--', linewidth=1.5, label='Perfect Agreement')
        ax.set_xlabel('True Jaccard Product Similarity', fontsize=11)
        ax.set_ylabel('PUCS Estimated Similarity (Hash Agreement)', fontsize=11)
        ax.set_title(f'{title}\n{n_hashes} hashes, {len(idx_a)} experiments',
                    fontsize=10, fontweight='bold')
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.legend(loc='upper left', fontsize=9)
        ax.text(0.98, 0.05, f"r={corr:.4f}\nMAE={mae:.4f}\nBias={bias:.4f}",
               transform=ax.transAxes, fontsize=9, va='bottom', ha='right',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.colorbar(sc, ax=ax, label='Absolute Error')

    plt.tight_layout()
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"Saved to {output_file}")
    plt.close()

BASE = '/media/8TB-2/sai_pucs'

# ChEMBL Binary
run_scatter(
    f'{BASE}/chembl_ecfp4_vectors.txt',
    {128: f'{BASE}/chembl_binary_hashes_128.npy',
     512: f'{BASE}/chembl_binary_hashes_512.npy'},
    f'{BASE}/chembl_ground_truth.npz',
    n_db=180000,
    title='ChEMBL ECFP4 Binary Vectors',
    output_file=f'{BASE}/results/chembl_binary/correlation/chembl_binary_scatter_final.png',
    n_pairs=10000)

# ChEMBL Float
run_scatter(
    f'{BASE}/chembl_morgan_vectors_norm.txt',
    {128: f'{BASE}/chembl_norm_hashes_128.npy',
     512: f'{BASE}/chembl_norm_hashes_512.npy'},
    f'{BASE}/chembl_float_subset_gt.npz',
    n_db=197000,
    title='ChEMBL Normalized Float Morgan Vectors',
    output_file=f'{BASE}/results/chembl_float/correlation/chembl_float_scatter_final.png',
    n_pairs=10000)

print('\nALL DONE!')
