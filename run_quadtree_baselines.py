import numpy as np, faiss, time
faiss.omp_set_num_threads(1)          # single thread, fair timing

SETS = {
 'Cemetery small (244)':  ('/media/8TB-3/unweighted_vectors_small/cemetery_data_vectors.csv',
                           '/media/8TB-3/unweighted_vectors_small/cemetery_query_vectors.csv'),
 'Sports small (238)':    ('/media/8TB-3/unweighted_vectors_small/sports_data_vectors.csv',
                           '/media/8TB-3/unweighted_vectors_small/sports_query_vectors.csv'),
 'Cemetery large (1144)': ('/media/8TB-4/asbmr/norm_quad_vectors/cemetery_data_vectors.csv',
                           '/media/8TB-4/asbmr/norm_quad_vectors/cemetery_query_vectors.csv'),
 'Sports large (1084)':   ('/media/8TB-4/asbmr/norm_quad_vectors/sports_data_vectors.csv',
                           '/media/8TB-4/asbmr/norm_quad_vectors/sports_query_vectors.csv'),
}
N_DB, N_Q, K, L = 100000, 1000, 10, 512

def load(path, n):
    rows = []
    with open(path) as f:
        f.readline()
        for _ in range(n):
            line = f.readline()
            if not line: break
            rows.append(np.array(line.split()[1:], dtype=np.float32))
    return np.stack(rows)

def jprod_rows(Q, D, sD):
    P = Q @ D.T
    return P / (Q.sum(1)[:, None] + sD[None, :] - P)

for name, (dp, qp) in SETS.items():
    print(f'\n===== {name} =====', flush=True)
    D, Q = load(dp, N_DB), load(qp, N_Q)
    sD = D.sum(1)

    # exact ground truth (Jprod)
    gt = np.vstack([np.argsort(-jprod_rows(Q[i:i+100], D, sD), axis=1)[:, :K]
                    for i in range(0, N_Q, 100)])

    # --- MIPS + exact Jprod rerank ---
    index = faiss.IndexFlatIP(D.shape[1]); index.add(D)
    for nc in [10, 100, 500, 1000]:
        t0 = time.time()
        _, idx = index.search(Q, nc)
        out = []
        for i in range(N_Q):
            c = D[idx[i]]; P = c @ Q[i]
            jp = P / (sD[idx[i]] + Q[i].sum() - P)
            out.append(idx[i][np.argsort(-jp)[:K]])
        t = time.time() - t0
        rec = np.mean([len(set(out[i]) & set(gt[i])) / K for i in range(N_Q)])
        print(f'MIPS cand={nc:5d}: recall@{K}={rec:.4f} QPS={N_Q/t:.0f}', flush=True)

    # --- real CWS sketch estimate vs true Jprod / J_wt ---
    rng = np.random.default_rng(42)
    ia = rng.choice(len(D), 1000, replace=False)
    ib = rng.choice(len(D), 1000, replace=False)
    X = np.vstack([D[ia], D[ib]]).astype(np.float64)
    mask = X > 0
    logX = np.log(np.where(mask, X, 1.0))
    match = np.zeros(1000)
    for k in range(L):
        r = -np.log(rng.uniform(size=X.shape[1])) - np.log(rng.uniform(size=X.shape[1]))
        c = -np.log(rng.uniform(size=X.shape[1])) - np.log(rng.uniform(size=X.shape[1]))
        b = rng.uniform(size=X.shape[1])
        t = np.floor(logX / r + b)
        a = np.where(mask, c / np.exp(r * (t - b + 1)), np.inf)
        i_star = a.argmin(1)
        t_star = t[np.arange(len(X)), i_star]
        match += (i_star[:1000] == i_star[1000:]) & (t_star[:1000] == t_star[1000:])
    est = match / L
    A, B = X[:1000], X[1000:]
    jp = (A*B).sum(1) / (A + B - A*B).sum(1)
    jw = np.minimum(A, B).sum(1) / np.maximum(A, B).sum(1)
    for lab, tru in [('Jprod', jp), ('J_wt', jw)]:
        e = est - tru
        print(f'CWS sketch vs true {lab}: MAE={np.abs(e).mean():.4f} '
              f'bias={e.mean():+.4f} corr={np.corrcoef(est, tru)[0,1]:.4f}', flush=True)
