import os, numpy as np
BASE = '/media/8TB-2/sai_pucs'
N_PAIRS, SEED = 10000, 42

def load_vectors(path, max_rows):
    out = []
    with open(path) as f:
        h = f.readline().split(); nr = int(h[0])
        for _ in range(min(nr, max_rows)):
            p = f.readline().split()
            out.append(np.array(p[1:], dtype=np.float32))
    return np.stack(out)

def jprod(A, B):
    d = np.einsum('ij,ij->i', A, B)
    den = A.sum(1) + B.sum(1) - d
    return np.divide(d, den, out=np.zeros_like(d), where=den > 0)

def run(name, vec_candidates, hf):
    print(f'\n=== {name} ===', flush=True)
    vec_path = next((p for p in vec_candidates if os.path.exists(p)), None)
    if vec_path is None:
        print('vector file not found, tried:', vec_candidates); return
    h128 = np.load(hf[128], mmap_mode='r')
    h256 = np.load(hf[256], mmap_mode='r')
    h512 = np.load(hf[512], mmap_mode='r')
    n = len(h128)
    V = load_vectors(vec_path, n)
    n_items = min(len(V), n)
    rng = np.random.default_rng(SEED)
    ia = rng.integers(0, n_items, N_PAIRS)
    ib = rng.integers(0, n_items, N_PAIRS)
    ib[ia == ib] = (ib[ia == ib] + 1) % n_items
    true = jprod(V[ia], V[ib])
    HA, HB = np.asarray(h512[ia]), np.asarray(h512[ib])
    print('first 128 of L=512 equals L=128 file :', np.array_equal(HA[:, :128], np.asarray(h128[ia])))
    print('first 256 of L=512 equals L=256 file :', np.array_equal(HA[:, :256], np.asarray(h256[ia])))
    b = (HA == HB).mean(0) - true.mean()      # bias of each hash function j
    for L in (128, 256, 512):
        bj = b[:L]
        sd = bj.std(ddof=1)
        print(f'L={L}: bias={bj.mean():+.4f}  sd over hash functions={sd:.4f}  t={bj.mean()/(sd/np.sqrt(L)):+.1f}')
    print('bias per block of 128:', [f'{b[i:i+128].mean():+.4f}' for i in range(0, 512, 128)])
    print('bias per block of 32 :', [f'{b[i:i+32].mean():+.4f}' for i in range(0, 512, 32)])
    print(f'share of hash functions with negative bias: {(b < 0).mean():.2f}')

run('ChEMBL Binary', [f'{BASE}/chembl_ecfp4_vectors.txt'],
    {L: f'{BASE}/chembl_binary_hashes_{L}.npy' for L in (128, 256, 512)})
run('DeepLab', [f'{BASE}/deeplab_vectors_8x8.txt', '/media/8TB-2/pucs_drive/data/deeplab_vectors_8x8.txt'],
    {L: f'{BASE}/deeplab_hashes_{L}_fixed.npy' for L in (128, 256, 512)})
