import numpy as np
import time
import subprocess
import struct
import sys

BASE     = '/media/8TB-2/sai_pucs'
N_HASHES = 512
SEED     = 42
N_VECS   = 1000

def npz_to_bin(npz_file, bin_file, max_rows=None):
    db = np.load(npz_file)
    vecs = db['vectors']
    if max_rows:
        vecs = vecs[:max_rows]
    vecs = vecs.astype(np.float32)
    with open(bin_file, 'wb') as f:
        f.write(struct.pack('ii', vecs.shape[0], vecs.shape[1]))
        f.write(vecs.tobytes())
    return vecs.shape

def run_binary(exe, bin_file):
    t0 = time.time()
    subprocess.run([exe, bin_file, str(N_HASHES), str(SEED)],
                  stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL)
    return time.time() - t0

def run_chum(data_txt, n_vectors):
    tmp_data  = f'{BASE}/tmp_chum_data.txt'
    tmp_query = f'{BASE}/tmp_chum_query.txt'
    with open(data_txt) as f:
        f.readline()
        lines = f.readlines()
    with open(tmp_data, 'w') as f:
        for i, line in enumerate(lines[:n_vectors]):
            vals = line.split()[1:]
            f.write(f'{i} ' + ' '.join(vals) + '\n')
    with open(tmp_query, 'w') as f:
        for i, line in enumerate(lines[n_vectors:n_vectors+100]):
            vals = line.split()[1:]
            f.write(f'{n_vectors+i} ' + ' '.join(vals) + '\n')
    t0 = time.time()
    subprocess.run(
        ['mpirun', '-n', '1',
         '/home/tphtf/ChumLSHMPI/chumlshmpi',
         tmp_data, tmp_query,
         '10', '128', '4', 'timing'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    return time.time() - t0

# Prepare binary files for npz datasets
print("Preparing binary files...")
npz_to_bin('/media/8TB-2/surechemblBIG_database.npz',
           f'{BASE}/surechembl_{N_VECS}.bin', N_VECS)
npz_to_bin('/media/8TB-2/zincoBIG_database.npz',
           f'{BASE}/zinc_{N_VECS}.bin', N_VECS)
print("Done!")

datasets = [
    {
        'name': 'ChEMBL Binary',
        'dim':  2048,
        'bin':  f'{BASE}/chembl_binary_{N_VECS}.bin',
        'txt':  f'{BASE}/chembl_ecfp4_vectors.txt',
    },
    {
        'name': 'DeepLab',
        'dim':  1344,
        'bin':  f'{BASE}/deeplab_{N_VECS}.bin',
        'txt':  '/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
    },
    {
        'name': 'SureChEMBL',
        'dim':  2048,
        'bin':  f'{BASE}/surechembl_{N_VECS}.bin',
        'txt':  None,
    },
    {
        'name': 'ZINC',
        'dim':  2048,
        'bin':  f'{BASE}/zinc_{N_VECS}.bin',
        'txt':  None,
    },
]

print("\n" + "="*75)
print(f"HASHING TIME: PUCS-C vs CWS vs Chum | N={N_VECS} | L={N_HASHES}")
print("="*75)
print(f"{'Dataset':<15} | {'PUCS':>10} {'ms/vec':>8} | {'CWS':>10} {'ms/vec':>8} | {'Chum':>10} {'ms/vec':>8}")
print("-"*75)

for ds in datasets:
    print(f"  {ds['name']}...", flush=True)

    # PUCS-C
    t_pucs = run_binary(f'{BASE}/pucs_sequential', ds['bin'])

    # CWS
    t_cws = run_binary(f'{BASE}/cws_sequential', ds['bin'])

    # Chum (only if txt file available)
    if ds['txt']:
        t_chum = run_chum(ds['txt'], N_VECS)
        chum_str = f"{t_chum:>10.2f}s {t_chum/N_VECS*1000:>8.2f}ms"
    else:
        # For npz datasets convert to txt first
        db = np.load(f'/media/8TB-2/{ds["name"].lower().replace(" ","")}BIG_database.npz'
                     if ds['name'] != 'SureChEMBL'
                     else '/media/8TB-2/surechemblBIG_database.npz')
        vecs = db['vectors'][:N_VECS+100]
        tmp_data  = f'{BASE}/tmp_chum_data.txt'
        tmp_query = f'{BASE}/tmp_chum_query.txt'
        with open(tmp_data, 'w') as f:
            for i in range(N_VECS):
                vals = ' '.join(f'{v:.6f}' for v in vecs[i])
                f.write(f'{i} {vals}\n')
        with open(tmp_query, 'w') as f:
            for i in range(100):
                vals = ' '.join(f'{v:.6f}' for v in vecs[N_VECS+i])
                f.write(f'{N_VECS+i} {vals}\n')
        t0 = time.time()
        subprocess.run(
            ['mpirun', '-n', '1',
             '/home/tphtf/ChumLSHMPI/chumlshmpi',
             tmp_data, tmp_query,
             '10', '128', '4', 'timing'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        t_chum = time.time() - t0
        chum_str = f"{t_chum:>10.2f}s {t_chum/N_VECS*1000:>8.2f}ms"

    print(f"{ds['name']:<15} | {t_pucs:>10.2f}s {t_pucs/N_VECS*1000:>8.2f}ms | {t_cws:>10.2f}s {t_cws/N_VECS*1000:>8.2f}ms | {chum_str}")

print("\nAll done!")
