import numpy as np
import time
import faiss
import sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')

BASE = '/media/8TB-2/sai_pucs'
N_DB = 15000
N_QUERIES = 2125
K = 10

print("Loading DeepLab vectors...")
vecs = []
with open('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt') as f:
    h = f.readline().split()
    for _ in range(int(h[0])):
        p = f.readline().split()
        vecs.append(np.array(p[1:], dtype=np.float32))

db_vecs    = np.stack(vecs[:N_DB])
query_vecs = np.stack(vecs[N_DB:N_DB+N_QUERIES])
print(f"DB: {db_vecs.shape}, Queries: {query_vecs.shape}")

def jprod_batch(Q, D):
    num = Q @ D.T
    sA  = Q.sum(axis=1, keepdims=True)
    sB  = D.sum(axis=1, keepdims=True)
    den = sA + sB.T - num
    return np.where(den > 0, num/den, 0.0)

# Ground truth
print("Computing ground truth...")
gt_indices = []
gt_scores  = []
batch = 100
for i in range(0, N_QUERIES, batch):
    q = query_vecs[i:i+batch]
    scores = jprod_batch(q, db_vecs)
    idx = np.argsort(-scores, axis=1)[:, :K]
    gt_indices.append(idx)
    gt_scores.append(scores[np.arange(len(q))[:,None], idx])
gt_indices = np.vstack(gt_indices)
gt_scores  = np.vstack(gt_scores)
print("Ground truth done!")

def compute_recall(pred, gt, k):
    recalls = []
    for i in range(len(pred)):
        recalls.append(len(set(pred[i,:k]) & set(gt[i,:k])) / k)
    return np.mean(recalls)

# MIPS + Jprod reranking
print("\nMIPS + Jprod reranking:")
index = faiss.IndexFlatIP(db_vecs.shape[1])
index.add(db_vecs)

for n_cand in [10, 50, 100, 500]:
    t0 = time.time()
    _, indices = index.search(query_vecs, n_cand)
    # Rerank by Jprod
    reranked = []
    for i in range(N_QUERIES):
        cands = db_vecs[indices[i]]
        q = np.tile(query_vecs[i], (n_cand,1))
        num = (q*cands).sum(1)
        den = (q+cands-q*cands).sum(1)
        jp = np.where(den>0, num/den, 0.0)
        reranked.append(indices[i][np.argsort(-jp)[:K]])
    reranked = np.array(reranked)
    t = time.time()-t0
    recall = compute_recall(reranked, gt_indices, K)
    print(f"  candidates={n_cand:4d}: recall@{K}={recall:.4f} "
          f"QPS={N_QUERIES/t:.1f} time={t*1000/N_QUERIES:.2f}ms/q")

# CWS MAE comparison
print("\nCWS vs PUCS MAE on DeepLab (float vectors):")
np.random.seed(42)
idx = np.random.choice(N_DB, size=(1000,2), replace=False)
A = db_vecs[idx[:,0]].astype(np.float64)
B = db_vecs[idx[:,1]].astype(np.float64)

# True Jprod
num = (A*B).sum(1)
den = (A+B-A*B).sum(1)
true_jp = np.where(den>0, num/den, 0.0)

# J_wt
jwt = (np.minimum(A,B).sum(1)) / (np.maximum(A,B).sum(1))

print(f"True Jprod: mean={true_jp.mean():.4f}")
print(f"J_wt as Jprod estimator:")
print(f"  MAE  = {np.abs(jwt-true_jp).mean():.4f}")
print(f"  Bias = {(jwt-true_jp).mean():+.4f}")
print(f"  Corr = {np.corrcoef(true_jp, jwt)[0,1]:.4f}")
print("Done!")
