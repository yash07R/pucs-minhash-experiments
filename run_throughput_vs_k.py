"""
Throughput/Latency vs k values for all three datasets.
Uses existing hashes - no rehashing needed.
"""
import numpy as np
import time
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

K_VALUES  = [1, 2, 5, 10, 50, 100, 1000]
N_QUERIES = 500
SEED      = 42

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

def measure_throughput(db_hashes, q_vectors, dim, n_hashes, n_queries, k_values):
    hasher = PUCSHasher(num_coordinates=dim, num_hash_functions=n_hashes,
                        max_arrivals=100, seed=SEED)
    latencies = {k: [] for k in k_values}

    for qi in range(n_queries):
        q_hashes = hasher.compute_all_hashes(q_vectors[qi], f"q_{qi}")
        q_arr    = np.array(q_hashes, dtype=np.int64)
        scores   = (db_hashes == q_arr[None,:]).sum(1)

        for k in k_values:
            t0 = time.perf_counter()
            np.argpartition(-scores, k)[:k]
            latencies[k].append((time.perf_counter()-t0)*1000)

    return latencies

datasets = [
    {
        'name':        'ChEMBL Binary',
        'vectors':     '/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
        'hashes':      '/media/8TB-2/sai_pucs/chembl_binary_hashes_512.npy',
        'n_db':        180000,
        'n_hashes':    512,
        'color':       'red',
    },
    {
        'name':        'ChEMBL Float',
        'vectors':     '/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt',
        'hashes':      '/media/8TB-2/sai_pucs/chembl_norm_hashes_512.npy',
        'n_db':        197000,
        'n_hashes':    512,
        'color':       'green',
    },
    {
        'name':        'DeepLab',
        'vectors':     '/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
        'hashes':      '/media/8TB-2/sai_pucs/deeplab_hashes_512_fixed.npy',
        'n_db':        15000,
        'n_hashes':    512,
        'color':       'blue',
    },
]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ds in datasets:
    print(f"\n{ds['name']}...")
    vectors, dim = load_vectors(ds['vectors'])
    db_hashes    = np.load(ds['hashes'])
    q_vectors    = vectors[ds['n_db']:ds['n_db']+N_QUERIES]
    print(f"  Loaded. Running {N_QUERIES} queries...")

    latencies = measure_throughput(
        db_hashes, q_vectors, dim,
        ds['n_hashes'], N_QUERIES, K_VALUES
    )

    mean_lat   = [np.mean(latencies[k]) for k in K_VALUES]
    throughput = [1000/l for l in mean_lat]

    print(f"  k=1: {mean_lat[0]:.2f}ms  k=1000: {mean_lat[-1]:.2f}ms")

    axes[0].plot(K_VALUES, mean_lat, 'o-',
                color=ds['color'], label=ds['name'], linewidth=2)
    axes[1].plot(K_VALUES, throughput, 'o-',
                color=ds['color'], label=ds['name'], linewidth=2)

axes[0].set_xlabel('k', fontsize=12)
axes[0].set_ylabel('Latency (ms/query)', fontsize=12)
axes[0].set_title('Query Latency vs k', fontsize=12, fontweight='bold')
axes[0].set_xscale('log')
axes[0].legend(fontsize=10)
axes[0].grid(alpha=0.3)

axes[1].set_xlabel('k', fontsize=12)
axes[1].set_ylabel('Throughput (queries/sec)', fontsize=12)
axes[1].set_title('Query Throughput vs k', fontsize=12, fontweight='bold')
axes[1].set_xscale('log')
axes[1].legend(fontsize=10)
axes[1].grid(alpha=0.3)

plt.tight_layout()
out = '/media/8TB-2/sai_pucs/results/throughput_vs_k.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"\nSaved to {out}")
