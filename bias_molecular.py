import os, sys
import numpy as np
sys.path.insert(0, '/media/8TB-2/sai_pucs')
import run_molecular_estimation as rme
from pucs_hasher import PUCSHasher

SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,1,2').split(',')]
CUR = {'seed': 42}

def my_init(dim):
    rme._h = PUCSHasher(num_coordinates=dim, num_hash_functions=rme.L, max_arrivals=100, seed=CUR['seed'])
rme._init = my_init

def analyze(name, kind, A, B, ha, hb, seed):
    jp, _ = rme.exact(A, B)
    E = (ha == hb) & (ha >= 0)
    b = E.mean(0) - jp.mean()              # bias of each hash function
    sd = b.std(ddof=1); m = b.mean()
    print(f'  seed {seed:>3} {name} {kind:15s} bias={m:+.4f}  sd_over_hash_functions={sd:.3f}  '
          f't={m/(sd/np.sqrt(len(b))):+.1f}  no-hash share={(ha < 0).mean():.5f}', flush=True)
    return m

for name, path in rme.SETS:
    print(f'\n===== {name} =====', flush=True)
    V = np.load(path)['vectors']
    D = V[:rme.N_DB].astype(np.float32); Q = V[rme.N_DB:rme.N_DB + rme.N_Q].astype(np.float32); del V
    rng = np.random.default_rng(42)
    ia = rng.choice(len(D), rme.N_Q, replace=False); ib = rng.choice(len(D), rme.N_Q, replace=False)
    A1, B1 = D[ia], D[ib]
    sD = D.sum(1); nb = np.empty(len(Q), dtype=int)
    for s in range(0, len(Q), 100):
        q = Q[s:s+100]; P = q @ D.T
        J = P / (q.sum(1)[:, None] + sD[None, :] - P)
        top = np.argpartition(-J, rme.K, axis=1)[:, :rme.K]
        nb[s:s+100] = top[np.arange(len(q)), rng.integers(0, rme.K, len(q))]
    A2, B2 = Q, D[nb]
    X = np.vstack([A1, B1, A2, B2]); n = rme.N_Q
    means = {'random': [], 'near-neighbour': []}
    for seed in SEEDS:
        CUR['seed'] = seed
        H = rme.hash_all(X, name)
        means['random'].append(analyze(name, 'random', A1, B1, H[:n], H[n:2*n], seed))
        means['near-neighbour'].append(analyze(name, 'near-neighbour', A2, B2, H[2*n:3*n], H[3*n:], seed))
    for k, v in means.items():
        print(f'  {name} {k}: bias per seed = {[round(x, 4) for x in v]}  mean over seeds = {np.mean(v):+.4f}', flush=True)
