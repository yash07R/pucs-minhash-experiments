# PUCS vs CWS estimation on SureChEMBL and ZINC (weighted molecular vectors).
# Same method as the quadtree runs: 512 hashes, error against exact J_prod.
import os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

SETS = [
 ('SureChEMBL', '/media/8TB-2/surechemblBIG_database.npz'),
 ('ZINC',       '/media/8TB-2/zincoBIG_database.npz'),
]
N_DB    = int(os.environ.get('N_DB', 100000))
N_Q     = int(os.environ.get('N_Q', 1000))
L       = int(os.environ.get('L', 512))
WORKERS = int(os.environ.get('WORKERS', 48))
K       = 10

_h = None
def _init(dim):
    global _h
    _h = PUCSHasher(num_coordinates=dim, num_hash_functions=L, max_arrivals=100, seed=42)

def _enc(x):
    # hash may be an int, a (r, k) pair, or None (no hash found); None -> -1
    if x is None: return -1
    if isinstance(x, (tuple, list, np.ndarray)): return int(x[0]) * 1000 + int(x[1])
    return int(x)

def _work(args):
    tag, start, block = args
    return start, np.array([[_enc(x) for x in _h.compute_all_hashes(v, f'{tag}_{start+i}')]
                            for i, v in enumerate(block)], dtype=np.int64)

def hash_all(X, tag):
    H = np.empty((len(X), L), dtype=np.int64)
    tasks = [(tag, s, X[s:s+8]) for s in range(0, len(X), 8)]
    t0 = time.time(); n = 0
    with Pool(WORKERS, initializer=_init, initargs=(X.shape[1],)) as p:
        for s, h in p.imap_unordered(_work, tasks):
            H[s:s+len(h)] = h; n += 1
            if n % 50 == 0:
                print(f'  [{tag}] {min(n*8, len(X))}/{len(X)} hashed, {time.time()-t0:.0f}s', flush=True)
    return H

def cws_estimate(A, B, rng):
    X = np.vstack([A, B]).astype(np.float64); n = len(A)
    mask = X > 0
    logX = np.log(np.where(mask, X, 1.0))
    match = np.zeros(n)
    for k in range(L):
        r = -np.log(rng.uniform(size=X.shape[1])) - np.log(rng.uniform(size=X.shape[1]))
        c = -np.log(rng.uniform(size=X.shape[1])) - np.log(rng.uniform(size=X.shape[1]))
        b = rng.uniform(size=X.shape[1])
        t = np.floor(logX / r + b)
        a = np.where(mask, c / np.exp(r * (t - b + 1)), np.inf)
        i_star = a.argmin(1)
        t_star = t[np.arange(len(X)), i_star]
        match += (i_star[:n] == i_star[n:]) & (t_star[:n] == t_star[n:])
    return match / L

def exact(A, B):
    A = A.astype(np.float64); B = B.astype(np.float64)
    jp = (A*B).sum(1) / (A + B - A*B).sum(1)
    jw = np.minimum(A, B).sum(1) / np.maximum(A, B).sum(1)
    return jp, jw

def stats(est, tru):
    e = est - tru
    corr = np.corrcoef(est, tru)[0, 1] if est.std() > 0 and tru.std() > 0 else float('nan')
    return f'MAE={np.abs(e).mean():.4f} bias={e.mean():+.4f} corr={corr:.4f}'

def report(name, kind, A, B, ha, hb, rng):
    jp, jw = exact(A, B)
    print(f'\n--- {name}, {kind} pairs (n={len(A)}) ---', flush=True)
    print(f'exact J_prod mean={jp.mean():.4f}   exact J_wt mean={jw.mean():.4f}   '
          f'mean(J_wt - J_prod)={np.mean(jw - jp):+.4f}   max={np.max(jw - jp):.4f}', flush=True)
    pucs = ((ha == hb) & (ha >= 0)).mean(1)
    cws = cws_estimate(A, B, rng)
    print(f'PUCS estimate vs J_prod: {stats(pucs, jp)}', flush=True)
    print(f'CWS  estimate vs J_prod: {stats(cws, jp)}', flush=True)
    print(f'CWS  estimate vs J_wt  : {stats(cws, jw)}', flush=True)

if __name__ == '__main__':
    for name, path in SETS:
        print(f'\n===== {name} =====', flush=True)
        V = np.load(path)['vectors']
        D = V[:N_DB].astype(np.float32); Q = V[N_DB:N_DB+N_Q].astype(np.float32)
        del V
        rng = np.random.default_rng(42)

        # (1) random pairs, same as the quadtree runs
        ia = rng.choice(len(D), N_Q, replace=False); ib = rng.choice(len(D), N_Q, replace=False)
        A1, B1 = D[ia], D[ib]

        # (2) near-neighbour pairs: each query with one of its true top-10 by J_prod
        sD = D.sum(1); nb = np.empty(len(Q), dtype=int)
        for s in range(0, len(Q), 100):
            q = Q[s:s+100]; P = q @ D.T
            J = P / (q.sum(1)[:, None] + sD[None, :] - P)
            top = np.argpartition(-J, K, axis=1)[:, :K]
            nb[s:s+100] = top[np.arange(len(q)), rng.integers(0, K, len(q))]
        A2, B2 = Q, D[nb]

        t0 = time.time()
        H = hash_all(np.vstack([A1, B1, A2, B2]), name)
        print(f'hashing done in {time.time()-t0:.0f}s', flush=True)
        n = N_Q
        report(name, 'random', A1, B1, H[:n], H[n:2*n], rng)
        report(name, 'near-neighbour', A2, B2, H[2*n:3*n], H[3*n:], rng)
