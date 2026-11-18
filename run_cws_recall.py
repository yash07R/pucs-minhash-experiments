"""
CWS LSH recall experiment on ChEMBL Binary
Uses CWS hash signatures with LSH banding
Compares recall@10 vs PUCS-LSH
"""
import numpy as np
import time
from collections import defaultdict
import sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')

BASE   = '/media/8TB-2/sai_pucs'
N_DB   = 180000
N_Q    = 3000
K      = 10
L      = 512   # hash functions
B      = 128   # bands
R      = 4     # rows per band (B*R=L)
SEED   = 42

print("Loading ChEMBL Binary vectors...")
vecs = []
with open(f'{BASE}/chembl_ecfp4_vectors.txt') as f:
    f.readline()
    for _ in range(N_DB + N_Q):
        p = f.readline().split()
        vecs.append(np.array(p[1:], dtype=np.float32))
db_vecs    = np.stack(vecs[:N_DB])
query_vecs = np.stack(vecs[N_DB:N_DB+N_Q])
print(f"DB: {db_vecs.shape}, Queries: {query_vecs.shape}")

# ── CWS hash function ─────────────────────────────────────────────
def cws_hash_batch(vecs, r_table, c_table, beta_table):
    """
    CWS hash for batch of vectors
    r,c,beta: shape (D,) per hash function
    Returns: hash value (argmin dim) per vector
    """
    N, D = vecs.shape
    best_a   = np.full(N, np.inf)
    best_dim = np.zeros(N, dtype=np.int32)

    for i in range(D):
        w = vecs[:, i]
        mask = w > 0
        if not mask.any():
            continue
        r = r_table[i]; c = c_table[i]; beta = beta_table[i]
        log_w = np.log(w[mask])
        t_i   = np.floor(log_w / r + beta)
        y_i   = np.exp(r * (t_i - beta))
        a_i   = c / y_i
        update = mask & (a_i < best_a) if mask.sum() == N else \
                 np.zeros(N, bool)
        # vectorized update
        idx = np.where(mask)[0]
        better = a_i < best_a[idx]
        best_a[idx[better]]   = a_i[better]
        best_dim[idx[better]] = i

    return best_dim

# ── Generate CWS signatures ───────────────────────────────────────
print(f"\nGenerating CWS signatures (L={L})...")
np.random.seed(SEED)

def gamma2(size):
    u1 = np.random.uniform(0,1,size)
    u2 = np.random.uniform(0,1,size)
    return -np.log(u1) - np.log(u2)

D = db_vecs.shape[1]
db_sigs = np.zeros((N_DB, L), dtype=np.int32)
q_sigs  = np.zeros((N_Q,  L), dtype=np.int32)

t0 = time.time()
for h in range(L):
    r_tab    = gamma2(D)
    c_tab    = gamma2(D)
    beta_tab = np.random.uniform(0,1,D)
    db_sigs[:, h] = cws_hash_batch(db_vecs,    r_tab, c_tab, beta_tab)
    q_sigs[:,  h] = cws_hash_batch(query_vecs, r_tab, c_tab, beta_tab)
    if (h+1) % 64 == 0:
        print(f"  {h+1}/{L} hashes done", flush=True)

print(f"Hashing done in {time.time()-t0:.1f}s")

# ── LSH Banding ───────────────────────────────────────────────────
print(f"\nBuilding LSH index (b={B}, r={R})...")
hash_tables = [defaultdict(list) for _ in range(B)]

for i in range(N_DB):
    for b in range(B):
        key = tuple(db_sigs[i, b*R:(b+1)*R])
        hash_tables[b][key].append(i)

# ── Query ─────────────────────────────────────────────────────────
print("Querying...")
t0 = time.time()
pred_indices = []

for i in range(N_Q):
    candidates = set()
    for b in range(B):
        key = tuple(q_sigs[i, b*R:(b+1)*R])
        candidates.update(hash_tables[b].get(key, []))

    if len(candidates) == 0:
        pred_indices.append(np.zeros(K, dtype=np.int32))
        continue

    cands = list(candidates)
    cand_vecs = db_vecs[cands]
    q = query_vecs[i]
    # rerank by Jprod
    num = cand_vecs @ q
    den = cand_vecs.sum(1) + q.sum() - num
    jp  = np.where(den>0, num/den, 0.0)
    top = np.argsort(-jp)[:K]
    pred_indices.append(np.array(cands)[top])

query_time = time.time() - t0
pred_indices = np.array([p[:K] if len(p)>=K
                         else np.pad(p,(0,K-len(p))) 
                         for p in pred_indices])

# ── Recall ────────────────────────────────────────────────────────
gt = np.load(f'{BASE}/chembl_ground_truth.npz')
gt_idx = gt['gt_indices'][:N_Q]

recalls = []
for i in range(N_Q):
    recalls.append(len(set(pred_indices[i,:K]) & 
                       set(gt_idx[i,:K])) / K)
recall = np.mean(recalls)

print(f"\nCWS-LSH Results (b={B}, r={R}, L={L}):")
print(f"  recall@{K}  = {recall:.4f}")
print(f"  QPS        = {N_Q/query_time:.1f}")
print(f"  query_time = {query_time*1000/N_Q:.2f}ms/query")
print("\nDone!")
