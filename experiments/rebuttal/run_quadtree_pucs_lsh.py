import os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

BASE = '/media/8TB-2/sai_pucs'
CACHE = BASE + '/quad_cache'
os.makedirs(CACHE, exist_ok=True)
SM, LG = '/media/8TB-3/unweighted_vectors_small/', '/media/8TB-4/asbmr/norm_quad_vectors/'
SETS = [
 ('cem_s', 'Cemetery small (244)',  SM+'cemetery_data_vectors.csv', SM+'cemetery_query_vectors.csv'),
 ('spo_s', 'Sports small (238)',    SM+'sports_data_vectors.csv',   SM+'sports_query_vectors.csv'),
 ('cem_l', 'Cemetery large (1144)', LG+'cemetery_data_vectors.csv', LG+'cemetery_query_vectors.csv'),
 ('spo_l', 'Sports large (1084)',   LG+'sports_data_vectors.csv',   LG+'sports_query_vectors.csv'),
]
N_DB, N_Q, K, L, WORKERS = 100000, 1000, 10, 512, 48
CONFIGS = [(3, 3), (3, 5), (32, 16), (64, 8), (128, 4)]   # (bands, rows)

def load(path, n, cache):
    if os.path.exists(cache):
        return np.load(cache)
    rows = []
    with open(path) as f:
        f.readline()
        for _ in range(n):
            line = f.readline()
            if not line: break
            rows.append(np.array(line.split()[1:], dtype=np.float32))
    X = np.stack(rows); np.save(cache, X)
    return X

_h = None
def _init(dim):
    global _h
    _h = PUCSHasher(num_coordinates=dim, num_hash_functions=L, max_arrivals=100, seed=42)

def _work(args):
    tag, start, block = args
    return start, np.array([_h.compute_all_hashes(v, f'{tag}_{start+i}')
                            for i, v in enumerate(block)], dtype=np.int32)

def hash_all(X, tag, out):
    if os.path.exists(out):
        return np.load(out)
    H = np.empty((len(X), L), dtype=np.int32)
    tasks = [(tag, s, X[s:s+32]) for s in range(0, len(X), 32)]
    t0 = time.time(); n = 0
    with Pool(WORKERS, initializer=_init, initargs=(X.shape[1],)) as p:
        for s, h in p.imap_unordered(_work, tasks):
            H[s:s+len(h)] = h; n += 1
            if n % 100 == 0:
                print(f'  [{tag}] {min(n*32, len(X))}/{len(X)} hashed, {time.time()-t0:.0f}s', flush=True)
    np.save(out, H)
    return H

def band_keys(H, b, r):
    Hb = (H[:, :b*r].astype(np.int64) + 1).astype(np.uint64).reshape(len(H), b, r)
    key = np.zeros((len(H), b), dtype=np.uint64)
    for j in range(r):
        key = key * np.uint64(1000003) + Hb[:, :, j]
    return key

def ground_truth(Q, D, sD):
    gt = np.empty((len(Q), K), dtype=np.int64)
    for s in range(0, len(Q), 100):
        q = Q[s:s+100]
        with np.errstate(divide='ignore', invalid='ignore'):
            P = q @ D.T
            Sc = np.nan_to_num(P / (q.sum(1)[:, None] + sD[None, :] - P), nan=0.0)
        gt[s:s+100] = np.argpartition(-Sc, K-1, axis=1)[:, :K]
    return gt

want = sys.argv[1:]
for tag, name, dp, qp in SETS:
    if want and not any(w.lower() in name.lower() for w in want):
        continue
    print(f'\n===== {name} =====', flush=True)
    D = load(dp, N_DB, f'{CACHE}/{tag}_D.npy'); Q = load(qp, N_Q, f'{CACHE}/{tag}_Q.npy')
    sD, sQ = D.sum(1), Q.sum(1)
    print(f'loaded D={D.shape} Q={Q.shape}', flush=True)
    Hd = hash_all(D, 'db', f'{CACHE}/{tag}_Hd.npy')
    Hq = hash_all(Q, 'q',  f'{CACHE}/{tag}_Hq.npy')
    print(f'empty hashes (-1): {(Hd < 0).mean():.5f}', flush=True)

    h1 = PUCSHasher(D.shape[1], L, 100, 42)
    t0 = time.time()
    for i in range(10):
        h1.compute_all_hashes(Q[i], f'cal_{i}')
    print(f'query hashing, Python, 1 core: {(time.time()-t0)/10*1000:.0f} ms/query (NOT included in QPS below)', flush=True)
    del h1

    gt = ground_truth(Q, D, sD)
    for b, r in CONFIGS:
        kd, kq = band_keys(Hd, b, r), band_keys(Hq, b, r)
        t0 = time.time(); index = []
        for j in range(b):
            o = np.argsort(kd[:, j], kind='stable'); index.append((kd[o, j], o))
        build_s = time.time() - t0
        rec, nc = [], []
        t0 = time.time()
        for i in range(N_Q):
            parts = []
            for j in range(b):
                sk, o = index[j]
                lo = np.searchsorted(sk, kq[i, j], 'left'); hi = np.searchsorted(sk, kq[i, j], 'right')
                if hi > lo: parts.append(o[lo:hi])
            c = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
            nc.append(len(c))
            pred = np.empty(0, np.int64)
            if len(c):
                P = (D @ Q[i])[c] if len(c) > N_DB // 8 else D[c] @ Q[i]
                pred = c[np.argsort(-(P / (sD[c] + sQ[i] - P)))[:K]]
            rec.append(len(set(pred.tolist()) & set(gt[i].tolist())) / K)
        t = time.time() - t0
        print(f'(bands={b:3d}, rows={r:2d}) recall@{K}={np.mean(rec):.4f} '
              f'candidates={np.mean(nc):.0f} ({np.mean(nc)/N_DB*100:.1f}% of DB) '
              f'{t*1000/N_Q:.2f} ms/q QPS={N_Q/t:.0f} build={build_s:.1f}s', flush=True)

    rng = np.random.default_rng(42)
    ia = rng.choice(len(D), 1000, replace=False); ib = rng.choice(len(D), 1000, replace=False)
    A, B = D[ia].astype(np.float64), D[ib].astype(np.float64)
    jp = (A*B).sum(1) / (A + B - A*B).sum(1)
    jw = np.minimum(A, B).sum(1) / np.maximum(A, B).sum(1)
    est = ((Hd[ia] == Hd[ib]) & (Hd[ia] >= 0)).mean(1)
    for lab, tru in (('Jprod', jp), ('J_wt', jw)):
        e = est - tru
        print(f'PUCS sketch vs true {lab}: MAE={np.abs(e).mean():.4f} bias={e.mean():+.4f} corr={np.corrcoef(est, tru)[0,1]:.4f}', flush=True)
