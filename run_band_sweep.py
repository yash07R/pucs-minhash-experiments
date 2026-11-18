import sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')
import numpy as np
import time
from pucs_hasher import PUCSHasher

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

def true_jprod_matrix(Q, DB):
    # Vectorized Jprod for all query-db pairs at once via matrix multiply
    dot = Q @ DB.T                      # (n_q, n_db)
    qsum = Q.sum(axis=1, keepdims=True) # (n_q, 1)
    dbsum = DB.sum(axis=1)              # (n_db,)
    denom = qsum + dbsum[None, :] - dot
    denom[denom <= 0] = 1e-9
    return dot / denom

def band_sweep(name, vectors_path, hash_file, n_queries, n_hashes=512, seed=42):
    print(f"\n{'='*60}\n{name}\n{'='*60}")
    hashes = np.load(hash_file, mmap_mode='r')
    db_size = hashes.shape[0]
    print(f"Loading vectors (need {db_size + n_queries} rows)...")
    vectors, dim = load_vectors(vectors_path, max_rows=db_size + n_queries)

    db_vectors = vectors[:db_size]
    db_hashes = np.array(hashes)  # load fully into memory
    query_vectors = vectors[db_size:db_size + n_queries]
    n_q = len(query_vectors)
    print(f"DB={db_size} Queries={n_q} Dim={dim}")

    print("Hashing queries (small set, fast)...")
    hasher = PUCSHasher(num_coordinates=dim, num_hash_functions=n_hashes,
                        max_arrivals=100, seed=seed)
    q_hashes = np.array([hasher.compute_all_hashes(query_vectors[i], f"q_{i}")
                         for i in range(n_q)])

    print("Computing true Jprod similarity (vectorized matrix multiply)...")
    t0 = time.time()
    # Do in chunks to control memory if DB is large
    chunk = 500
    true_sims = np.zeros((n_q, db_size), dtype=np.float32)
    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        true_sims[start:end] = true_jprod_matrix(query_vectors[start:end], db_vectors)
    print(f"Done in {time.time()-t0:.1f}s")

    K_MAX = 100
    true_top = np.argsort(-true_sims, axis=1)[:, :K_MAX]

    # Valid (b, r) splits of n_hashes
    divisors = [d for d in range(1, n_hashes+1) if n_hashes % d == 0]
    configs = [(b, n_hashes // b) for b in divisors if 2 <= b <= n_hashes // 2]

    results = []
    for b, r in configs:
        t_thresh = (1.0 / b) ** (1.0 / r)
        t0 = time.time()

        # Build b hash tables from db_hashes
        band_tables = []
        for band_i in range(b):
            table = {}
            band_slice = db_hashes[:, band_i*r:(band_i+1)*r]
            for idx in range(db_size):
                key = band_slice[idx].tobytes()
                table.setdefault(key, []).append(idx)
            band_tables.append(table)
        build_time = time.time() - t0

        # Query each band table, union candidates
        t0 = time.time()
        recalls_10, recalls_100 = [], []
        query_times = []
        for qi in range(n_q):
            qt0 = time.time()
            candidates = set()
            for band_i in range(b):
                key = q_hashes[qi, band_i*r:(band_i+1)*r].tobytes()
                if key in band_tables[band_i]:
                    candidates.update(band_tables[band_i][key])
            query_times.append(time.time() - qt0)

            if candidates:
                cand_arr = np.array(list(candidates))
                cand_sims = true_sims[qi, cand_arr]
                ranked = cand_arr[np.argsort(-cand_sims)]
            else:
                ranked = np.array([], dtype=int)

            true10 = set(true_top[qi, :10].tolist())
            true100 = set(true_top[qi, :100].tolist())
            r10 = len(set(ranked[:10].tolist()) & true10) / 10
            r100 = len(set(ranked[:100].tolist()) & true100) / 100
            recalls_10.append(r10)
            recalls_100.append(r100)
        query_time_total = time.time() - t0

        mean_qt = np.mean(query_times) * 1000
        mean_r10 = np.mean(recalls_10)
        mean_r100 = np.mean(recalls_100)
        print(f"b={b:4d} r={r:4d} t_thresh={t_thresh:.3f} | "
              f"recall@10={mean_r10:.4f} recall@100={mean_r100:.4f} | "
              f"build={build_time:.1f}s query={mean_qt:.2f}ms/query")

        results.append(dict(b=b, r=r, threshold=t_thresh,
                             recall_10=mean_r10, recall_100=mean_r100,
                             build_time=build_time, mean_query_ms=mean_qt))

    np.savez(f'/media/8TB-2/sai_pucs/results/band_sweep_{name.replace(" ","_")}.npz',
             results=results)
    return results

all_results = {}
all_results['ChEMBL_Binary'] = band_sweep(
    'ChEMBL Binary', '/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
    '/media/8TB-2/sai_pucs/chembl_binary_hashes_512.npy', n_queries=3000)

all_results['ChEMBL_Float'] = band_sweep(
    'ChEMBL Float', '/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt',
    '/media/8TB-2/sai_pucs/chembl_norm_hashes_512.npy', n_queries=3000)

all_results['DeepLab'] = band_sweep(
    'DeepLab', '/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
    '/media/8TB-2/sai_pucs/deeplab_hashes_512_fixed.npy', n_queries=2125)

print("\n\n=== ALL BAND SWEEPS DONE ===")
