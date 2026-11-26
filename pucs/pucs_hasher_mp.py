import numpy as np
import time
import multiprocessing as mp
from pucs_hasher import PUCSHasher

def hash_chunk(args):
    chunk_id, global_start, vectors_chunk, dim, n_hashes, max_arrivals, seed = args
    hasher = PUCSHasher(num_coordinates=dim, num_hash_functions=n_hashes,
                        max_arrivals=max_arrivals, hash_chunk_size=16, seed=seed)
    n = len(vectors_chunk)
    hashes = np.zeros((n, n_hashes), dtype=np.int64)
    t0 = time.time()
    for i, vec in enumerate(vectors_chunk):
        hashes[i] = hasher.compute_all_hashes(vec, f"db_{global_start + i}")
        if (i+1) % 5000 == 0:
            elapsed = time.time()-t0; rate=(i+1)/elapsed
            print(f"  Worker {chunk_id}: {i+1}/{n} | {rate:.0f} vec/s | ETA={(n-i-1)/rate/60:.1f}min", flush=True)
    print(f"  Worker {chunk_id}: done {n} vectors in {time.time()-t0:.1f}s", flush=True)
    return chunk_id, hashes

def hash_database_multiprocess(vectors, dim, n_hashes=512, max_arrivals=100,
                                n_workers=None, seed=42, output_file=None):
    N = len(vectors)
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() // 2)
    print(f"\nHashing {N} vectors using {n_workers} workers...")
    print(f"  Dim:{dim}  Hashes:{n_hashes}  Seed:{seed}")
    chunk_size = N // n_workers
    args = []
    for w in range(n_workers):
        start = w * chunk_size
        end   = start + chunk_size if w < n_workers-1 else N
        args.append((w, start, vectors[start:end], dim, n_hashes, max_arrivals, seed))
        print(f"  Worker {w}: vectors {start}-{end-1}")
    t0 = time.time()
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(hash_chunk, args)
    total_time = time.time()-t0
    print(f"\nAll done in {total_time:.1f}s ({total_time/N*1000:.1f}ms/vector)")
    results.sort(key=lambda x: x[0])
    all_hashes = np.vstack([r[1] for r in results])
    print(f"Hash matrix shape: {all_hashes.shape}")
    if output_file:
        np.save(output_file, all_hashes)
        print(f"Saved to {output_file}")
    return all_hashes

if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/media/8TB-2/sai_pucs')
    print("Testing correctness...")
    np.random.seed(99)
    vectors = np.random.dirichlet([0.1]*100, size=100).astype(np.float32)
    vectors[vectors < 0.05] = 0
    row_sums = vectors.sum(axis=1, keepdims=True)
    row_sums[row_sums==0] = 1
    vectors = vectors/row_sums
    print(f"Test: {vectors.shape}, sparsity={((vectors==0).mean()*100):.1f}%")
    print("\nSingle process...")
    hasher = PUCSHasher(num_coordinates=100, num_hash_functions=64, seed=42)
    t0 = time.time()
    single = np.array([hasher.compute_all_hashes(v, f"db_{i}") for i,v in enumerate(vectors)])
    single_time = time.time()-t0
    print(f"  Done in {single_time:.2f}s")
    print("\nMultiprocessing (4 workers)...")
    t0 = time.time()
    mp_hashes = hash_database_multiprocess(vectors=vectors, dim=100, n_hashes=64, n_workers=4, seed=42)
    mp_time = time.time()-t0
    match = (single==mp_hashes).all(axis=1).sum()
    print(f"\nVectors matching: {match}/{len(vectors)}")
    print(f"Identical: {(single==mp_hashes).all()}")
    print(f"Single: {single_time:.2f}s  MP: {mp_time:.2f}s  Speedup: {single_time/mp_time:.1f}x")
