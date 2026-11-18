import numpy as np, time, sys
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

def measure_indexing(vectors_file, n_db, dim, label):
    print(f"\n{label}")
    vectors = []
    with open(vectors_file) as f:
        h = f.readline().split()
        nr, nd = int(h[0]), int(h[1])
        for i in range(n_db):
            p = f.readline().split()
            vectors.append(np.array(p[1:], dtype=np.float32))
    vectors = np.stack(vectors)
    print(f"  Loaded {len(vectors)} vectors")

    for n_hashes in [128, 256, 512]:
        hasher = PUCSHasher(num_coordinates=nd,
                           num_hash_functions=n_hashes, seed=42)
        t0 = time.time()
        for i, v in enumerate(vectors):
            hasher.compute_all_hashes(v, f"db_{i}")
        indexing_time = time.time() - t0
        print(f"  L={n_hashes}: indexing={indexing_time:.1f}s "
              f"({indexing_time/n_db*1000:.1f}ms/vector)")

# DeepLab
measure_indexing('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
                15000, 1344, 'DeepLab (15k, 1344 dims)')

# ChEMBL Binary
measure_indexing('/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
                180000, 2048, 'ChEMBL Binary (180k, 2048 dims)')

# ChEMBL Float
measure_indexing('/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt',
                197000, 4096, 'ChEMBL Float (197k, 4096 dims)')

print('\nALL DONE!')
