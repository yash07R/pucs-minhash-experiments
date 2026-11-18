import numpy as np
SETS = {
 'Cemetery small': '/media/8TB-3/unweighted_vectors_small/cemetery',
 'Cemetery large': '/media/8TB-4/asbmr/norm_quad_vectors/cemetery',
}
def load(path, n):
    rows = []
    with open(path) as f:
        f.readline()
        for _ in range(n):
            line = f.readline()
            if not line: break
            rows.append(np.array(line.split()[1:], dtype=np.float32))
    return np.stack(rows)
for name, pre in SETS.items():
    D = load(pre + '_data_vectors.csv', 20000)
    Q = load(pre + '_query_vectors.csv', 20)
    sD = D.sum(1)
    print(f'\n== {name} ==  dims={D.shape[1]}')
    print(f'row sums of database: mean={sD.mean():.2f} std={sD.std():.2f} min={sD.min():.2f} max={sD.max():.2f}')
    print(f'unique database rows: {len(np.unique(D, axis=0))} of {len(D)}')
    inner, hits, ranks, tied = [], [], [], []
    for q in Q:
        P = D @ q
        J = P / (q.sum() + sD - P)
        true10 = np.argsort(-J)[:10]
        ip_order = np.argsort(-P)
        pos = np.empty(len(D), int); pos[ip_order] = np.arange(len(D))
        hits.append(len(set(true10) & set(ip_order[:100])))
        ranks.append(np.median(pos[true10]))
        tied.append(int((J >= J[true10[-1]] - 1e-9).sum()))
        inner.append(np.corrcoef(P, J)[0, 1])
    print(f'true top-10 found in top-100 by inner product (avg of 10): {np.mean(hits):.2f}')
    print(f'median inner-product rank of the true top-10: {np.mean(ranks):.0f} of {len(D)}')
    print(f'correlation inner product vs Jprod over database: {np.mean(inner):.3f}')
    print(f'vectors tied with the 10th true neighbour: {np.mean(tied):.1f}')
