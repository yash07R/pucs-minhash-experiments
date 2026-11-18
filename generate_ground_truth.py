import time
import numpy as np

VECTORS_FILE      = "/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt"
GROUND_TRUTH_FILE = "/media/8TB-2/sai_pucs/chembl_ground_truth.npz"
N_DATABASE        = 180_000
MAX_K             = 1000

def load_vectors(filepath):
    vectors = []
    with open(filepath, 'r') as f:
        header = f.readline().strip().split()
        num_rows = int(header[0])
        num_dim  = int(header[1])
        for _ in range(num_rows):
            parts = f.readline().strip().split()
            vectors.append(np.array(parts[1:], dtype=np.float32))
    return np.stack(vectors), num_dim

def jprod_matrix(query, database):
    dot    = database @ query
    sum_db = database.sum(axis=1)
    sum_q  = query.sum()
    denom  = sum_db + sum_q - dot
    denom  = np.where(denom > 0, denom, 1.0)
    return dot / denom

def main():
    print("=" * 60)
    print("GROUND TRUTH GENERATION")
    print("=" * 60)

    print("\nLoading vectors...")
    vectors, dim = load_vectors(VECTORS_FILE)
    db_vectors = vectors[:N_DATABASE]
    q_vectors  = vectors[N_DATABASE:]
    n_queries  = len(q_vectors)
    print(f"  Database: {len(db_vectors)}  Queries: {n_queries}  Dim: {dim}")

    gt_indices = np.zeros((n_queries, MAX_K), dtype=np.int32)
    gt_scores  = np.zeros((n_queries, MAX_K), dtype=np.float32)

    print(f"\nComputing exact Jprod for all {n_queries} queries...")
    t0 = time.time()
    for qi in range(n_queries):
        sims    = jprod_matrix(q_vectors[qi], db_vectors)
        top_idx = np.argsort(-sims)[:MAX_K]
        gt_indices[qi] = top_idx
        gt_scores[qi]  = sims[top_idx]
        if (qi + 1) % 200 == 0:
            elapsed   = time.time() - t0
            remaining = (n_queries - qi - 1) / ((qi + 1) / elapsed)
            print(f"  Query {qi+1}/{n_queries} | elapsed={elapsed:.0f}s | ETA={remaining:.0f}s")

    print(f"\nDone in {time.time()-t0:.1f}s")
    np.savez(GROUND_TRUTH_FILE,
             gt_indices=gt_indices,
             gt_scores=gt_scores,
             n_database=N_DATABASE,
             n_queries=n_queries,
             max_k=MAX_K,
             dim=dim)
    print(f"Saved to {GROUND_TRUTH_FILE}")
    print(f"\nPreview Query 0 top-10 indices: {gt_indices[0, :10]}")
    print(f"Preview Query 0 top-10 scores:  {gt_scores[0, :10]}")

if __name__ == "__main__":
    main()
