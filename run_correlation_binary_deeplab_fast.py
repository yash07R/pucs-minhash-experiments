import numpy as np
import matplotlib.pyplot as plt

def jprod(a, b):
    dot = np.dot(a, b)
    denom = a.sum() + b.sum() - dot
    return float(dot/denom) if denom > 0 else 0.0

def load_vectors(path):
    vectors = []
    with open(path) as f:
        h = f.readline().split()
        nr, nd = int(h[0]), int(h[1])
        for _ in range(nr):
            p = f.readline().split()
            vectors.append(np.array(p[1:], dtype=np.float32))
    return np.stack(vectors)

def run_fast_correlation(vectors_path, hash_files, n_pairs, title, output_file, seed=42):
    print(f"\n{title}")
    print(f"Loading vectors from {vectors_path}...")
    vectors = load_vectors(vectors_path)

    min_hashed = min(np.load(hf, mmap_mode='r').shape[0] for hf in hash_files.values())
    vectors = vectors[:min_hashed]
    print(f"Using first {min_hashed} vectors (matches hash file sizes)")

    rng = np.random.default_rng(seed)
    n = len(vectors)
    idx_a = rng.integers(0, n, n_pairs)
    idx_b = rng.integers(0, n, n_pairs)
    same = idx_a == idx_b
    idx_b[same] = (idx_b[same] + 1) % n

    print(f"Computing true Jprod for {n_pairs} pairs...")
    true_sims = np.array([jprod(vectors[idx_a[i]], vectors[idx_b[i]]) for i in range(n_pairs)])
    print(f"Mean={true_sims.mean():.4f} Min={true_sims.min():.4f} Max={true_sims.max():.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax_idx, n_hashes in enumerate(sorted(hash_files.keys())):
        print(f"Loading precomputed hashes L={n_hashes}...")
        hashes = np.load(hash_files[n_hashes])
        hA = hashes[idx_a]
        hB = hashes[idx_b]
        estimated = (hA == hB).sum(axis=1) / n_hashes
        abs_error = np.abs(estimated - true_sims)
        bias = float(np.mean(estimated - true_sims))
        rmse = float(np.sqrt(np.mean((estimated - true_sims) ** 2)))
        corr = float(np.corrcoef(true_sims, estimated)[0, 1])
        mae = float(abs_error.mean())
        print(f"L={n_hashes}: Bias={bias:.4f} RMSE={rmse:.4f} r={corr:.4f} MAE={mae:.4f}")

        ax = axes[ax_idx]
        sc = ax.scatter(true_sims, estimated, c=abs_error, cmap='viridis', s=10)
        ax.plot([0, 1], [0, 1], 'r--', label='Perfect Agreement')
        ax.set_xlabel('True Jaccard Product Similarity')
        ax.set_ylabel('PUCS Estimated Similarity (Hash Agreement)')
        ax.set_title(f'{title}\n{n_hashes} hashes, {n_pairs} experiments')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc='upper left')
        ax.text(0.98, 0.05, f"r={corr:.4f}\nMAE={mae:.4f}\nBias={bias:.4f}",
                transform=ax.transAxes, fontsize=9, va='bottom', ha='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.colorbar(sc, ax=ax, label='Absolute Error')

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Saved to {output_file}")
    plt.close()

run_fast_correlation(
    vectors_path='/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
    hash_files={128: '/media/8TB-2/sai_pucs/chembl_binary_hashes_128.npy',
                512: '/media/8TB-2/sai_pucs/chembl_binary_hashes_512.npy'},
    n_pairs=10000,
    title='ChEMBL ECFP4 Binary Vectors',
    output_file='/media/8TB-2/sai_pucs/results/chembl_binary/correlation/chembl_binary_scatter.png',
)

run_fast_correlation(
    vectors_path='/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
    hash_files={128: '/media/8TB-2/sai_pucs/deeplab_hashes_128_fixed.npy',
                512: '/media/8TB-2/sai_pucs/deeplab_hashes_512_fixed.npy'},
    n_pairs=1000,
    title='DeepLab v3 8x8 Vectors (Pascal VOC)',
    output_file='/media/8TB-2/sai_pucs/results/deeplab/correlation/deeplab_scatter.png',
)

print("\nAll done!")
