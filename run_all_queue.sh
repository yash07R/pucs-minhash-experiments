#!/bin/bash
echo "Starting full pipeline queue..."

# 1. Hash ChEMBL binary
echo "=== Step 1: Hashing ChEMBL Binary ==="
python3 -c "
import sys, numpy as np
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher_mp import hash_database_multiprocess
vectors = []
with open('/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt') as f:
    h = f.readline().split(); nr,nd = int(h[0]),int(h[1])
    for _ in range(nr):
        p = f.readline().split()
        vectors.append(np.array(p[1:], dtype=np.float32))
vectors = np.stack(vectors)
for n_hashes in [128, 256, 512]:
    print(f'Hashing binary L={n_hashes}...')
    hash_database_multiprocess(vectors=vectors[:180000], dim=nd,
        n_hashes=n_hashes, n_workers=56, seed=42,
        output_file=f'/media/8TB-2/sai_pucs/chembl_binary_hashes_{n_hashes}.npy')
print('Binary hashing DONE!')
"

# 2. Hash ChEMBL Float L=128 and L=256 (512 already done)
echo "=== Step 2: Hashing ChEMBL Float L=128,256 ==="
python3 -c "
import sys, numpy as np
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher_mp import hash_database_multiprocess
vectors = []
with open('/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt') as f:
    h = f.readline().split(); nr,nd = int(h[0]),int(h[1])
    for _ in range(nr):
        p = f.readline().split()
        vectors.append(np.array(p[1:], dtype=np.float32))
vectors = np.stack(vectors)
for n_hashes in [128, 256]:
    print(f'Hashing float L={n_hashes}...')
    hash_database_multiprocess(vectors=vectors[:197000], dim=nd,
        n_hashes=n_hashes, n_workers=56, seed=42,
        output_file=f'/media/8TB-2/sai_pucs/chembl_norm_hashes_{n_hashes}.npy')
print('Float L=128,256 hashing DONE!')
"

# 3. Hash DeepLab L=128 and L=256 (512 already done)
echo "=== Step 3: Hashing DeepLab L=128,256 ==="
python3 -c "
import sys, numpy as np
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher_mp import hash_database_multiprocess
vectors = []
with open('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt') as f:
    h = f.readline().split(); nr,nd = int(h[0]),int(h[1])
    for _ in range(nr):
        p = f.readline().split()
        vectors.append(np.array(p[1:], dtype=np.float32))
vectors = np.stack(vectors)
for n_hashes in [128, 256]:
    print(f'Hashing DeepLab L={n_hashes}...')
    hash_database_multiprocess(vectors=vectors[:15000], dim=nd,
        n_hashes=n_hashes, n_workers=56, seed=42,
        output_file=f'/media/8TB-2/sai_pucs/deeplab_hashes_{n_hashes}_fixed.npy')
print('DeepLab L=128,256 hashing DONE!')
"

# Helper function for recall
run_recall() {
    local VECTORS_FILE=$1
    local DB_SIZE=$2
    local N_QUERIES=$3
    local N_HASHES=$4
    local HASHES_FILE=$5
    local RESULTS_FILE=$6
    local DATASET=$7
    local K_MAX=$8

    python3 -c "
import sys, numpy as np, time
sys.path.insert(0, '/media/8TB-2/sai_pucs')
from pucs_hasher import PUCSHasher

vectors = []
with open('$VECTORS_FILE') as f:
    h = f.readline().split(); nr,nd = int(h[0]),int(h[1])
    for _ in range(nr):
        p = f.readline().split()
        vectors.append(np.array(p[1:], dtype=np.float32))
vectors = np.stack(vectors)
db = vectors[:$DB_SIZE]
q  = vectors[$DB_SIZE:$DB_SIZE+$N_QUERIES]
print(f'$DATASET L=$N_HASHES: DB={len(db)} Q={len(q)} Dim={nd}')

db_hashes = np.load('$HASHES_FILE')
hasher = PUCSHasher(num_coordinates=nd, num_hash_functions=$N_HASHES, seed=42)

def jprod_matrix(query, database):
    dot = database @ query
    denom = database.sum(1) + query.sum() - dot
    return dot / np.where(denom>0, denom, 1.0)

K_MAX = $K_MAX
K_VALUES = [1, 10, 100] if K_MAX==100 else [1, 10, 100, 1000]
recalls = {k:[] for k in K_VALUES}
q_times = []
t0 = time.time()

for qi in range(len(q)):
    true_sims = jprod_matrix(q[qi], db)
    true_top  = np.argsort(-true_sims)[:K_MAX]
    qt = time.time()
    q_hashes = hasher.compute_all_hashes(q[qi], f'q_{qi}')
    q_arr    = np.array(q_hashes, dtype=np.int64)
    scores   = (db_hashes == q_arr[None,:]).sum(1)
    pucs_top = np.argsort(-scores)[:K_MAX]
    q_times.append(time.time()-qt)
    for k in K_VALUES:
        recalls[k].append(len(set(true_top[:k].tolist())&set(pucs_top[:k].tolist()))/k)
    if (qi+1)%500==0:
        elapsed=time.time()-t0
        print(f'  Q{qi+1}/{len(q)} | ' + '  '.join(f'recall@{k}={np.mean(recalls[k]):.4f}' for k in K_VALUES))

ra = {k:np.array(recalls[k]) for k in K_VALUES}
print(f'$DATASET L=$N_HASHES Results:')
for k in K_VALUES:
    print(f'  recall@{k}: {ra[k].mean():.4f}')
print(f'  Query time: {np.mean(q_times)*1000:.1f}ms/query')
kwargs = {f'recalls_{k}':ra[k] for k in K_VALUES}
kwargs['query_times'] = np.array(q_times)
kwargs['n_hashes'] = $N_HASHES
np.savez('$RESULTS_FILE', **kwargs)
print(f'Saved to $RESULTS_FILE')
"
}

# 4. ChEMBL Float Recall (L=128, 256, 512)
echo "=== Step 4: ChEMBL Float Recall ==="
for L in 128 256 512; do
    run_recall \
        /media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt \
        197000 3000 $L \
        /media/8TB-2/sai_pucs/chembl_norm_hashes_${L}.npy \
        /media/8TB-2/sai_pucs/results/chembl_float/recall/chembl_float_recall_L${L}.npz \
        "ChEMBL_Float" 1000
done

# 5. ChEMBL Binary Recall (L=128, 256, 512)
echo "=== Step 5: ChEMBL Binary Recall ==="
for L in 128 256 512; do
    run_recall \
        /media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt \
        180000 3000 $L \
        /media/8TB-2/sai_pucs/chembl_binary_hashes_${L}.npy \
        /media/8TB-2/sai_pucs/results/chembl_binary/recall/chembl_binary_recall_L${L}.npz \
        "ChEMBL_Binary" 1000
done

# 6. DeepLab Recall (L=128, 256, 512)
echo "=== Step 6: DeepLab Recall ==="
for L in 128 256 512; do
    run_recall \
        /home/ssmhp/Jprod/deeplab_vectors_8x8.txt \
        15000 2125 $L \
        /media/8TB-2/sai_pucs/deeplab_hashes_${L}_fixed.npy \
        /media/8TB-2/sai_pucs/results/deeplab/recall/deeplab_recall_L${L}.npz \
        "DeepLab" 100
done

echo "=== ALL DONE! ==="
