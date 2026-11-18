import numpy as np
SETS = {
 'Cemetery small': '/media/8TB-3/unweighted_vectors_small/cemetery_data_vectors.csv',
 'Sports large':   '/media/8TB-4/asbmr/norm_quad_vectors/sports_data_vectors.csv',
}
L, N = 512, 1000
def load(path, n):
    rows = []
    with open(path) as f:
        f.readline()
        for _ in range(2 * n):
            rows.append(np.array(f.readline().split()[1:], dtype=np.float64))
    return np.stack(rows)
for name, path in SETS.items():
    X = load(path, N); D = X.shape[1]
    A, B = X[:N], X[N:]
    mask = X > 0
    logX = np.log(np.where(mask, X, 1.0))
    rng = np.random.default_rng(42)
    hits = {'c/y': np.zeros(N), 'c/(y*e^r)': np.zeros(N)}
    rows = np.arange(2 * N)
    for _ in range(L):
        r = -np.log(rng.uniform(size=D)) - np.log(rng.uniform(size=D))
        c = -np.log(rng.uniform(size=D)) - np.log(rng.uniform(size=D))
        b = rng.uniform(size=D)
        t = np.floor(logX / r + b)
        y = np.exp(r * (t - b))
        for tag, a in (('c/y', c / y), ('c/(y*e^r)', c / (y * np.exp(r)))):
            a = np.where(mask, a, np.inf)
            i = a.argmin(1); ts = t[rows, i]
            hits[tag] += (i[:N] == i[N:]) & (ts[:N] == ts[N:])
    jp = (A*B).sum(1) / (A + B - A*B).sum(1)
    jw = np.minimum(A, B).sum(1) / np.maximum(A, B).sum(1)
    print(f'--- {name} ---')
    for tag, h in hits.items():
        e = h / L
        for lab, tru in (('J_wt', jw), ('Jprod', jp)):
            print(f'{tag:10s} vs {lab:5s}: bias={np.mean(e - tru):+.4f} MAE={np.mean(np.abs(e - tru)):.4f}')
