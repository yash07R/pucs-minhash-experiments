# Sparsity of each dataset: non-zeros per vector, non-zero ratio, mean non-zero value.
# Usage: python3 sparsity_check.py [n_vectors]      (default: first 20000 vectors of each set)
import sys
import numpy as np

B  = '/media/8TB-2/sai_pucs/'
SM = '/media/8TB-3/unweighted_vectors_small/'
LG = '/media/8TB-4/asbmr/norm_quad_vectors/'
SETS = [
 ('ChEMBL',         B + 'chembl_ecfp4_vectors.txt'),
 ('SureChEMBL',     '/media/8TB-2/surechemblBIG_database.npz'),
 ('ZINC',           '/media/8TB-2/zincoBIG_database.npz'),
 ('Cemetery small', SM + 'cemetery_data_vectors.csv'),
 ('Sports small',   SM + 'sports_data_vectors.csv'),
 ('Cemetery large', LG + 'cemetery_data_vectors.csv'),
 ('Sports large',   LG + 'sports_data_vectors.csv'),
 ('DeepLab',        B + 'deeplab_vectors_8x8.txt'),
]

def load(path, n):
    if path.endswith('.npz'):
        return np.load(path)['vectors'][:n].astype(np.float32)
    rows = []
    with open(path) as f:
        first, second = f.readline().split(), f.readline().split()
        if len(first) == len(second):          # no header line: the first line is a vector
            rows.append(np.array(first[1:], dtype=np.float32))
        rows.append(np.array(second[1:], dtype=np.float32))
        for line in f:
            if len(rows) >= n: break
            rows.append(np.array(line.split()[1:], dtype=np.float32))   # first column is the id
    return np.stack(rows[:n])

def stats(X):
    nz = X != 0
    return nz.sum(1).mean(), 100 * nz.mean(), X[nz].mean(), X.shape

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    print(f'first {n} vectors of each set\n')
    print('| Dataset | Non-zeros per vector | Non-zero ratio | Mean non-zero value | Dim |')
    print('|---|---|---|---|---|')
    for name, path in SETS:
        k, ratio, mean, shape = stats(load(path, n))
        print(f'| {name} | {k:.0f} | {ratio:.1f}% | {mean:.3f} | {shape[1]} |', flush=True)
