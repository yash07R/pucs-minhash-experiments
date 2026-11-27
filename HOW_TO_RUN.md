# Running the rebuttal experiments on new datasets

This page is for rerunning the experiments from the KDD rebuttal (CWS and MIPS baselines, PUCS-LSH, hashing time, sparsity, bias) on new vectors. The README says what each script does; this page says what to change. The original paper figures (July work) are listed at the end. The appendix lists the paths and parameters found in every script.

## 1. Input formats
- Vectors must be non-negative with every value in [0, 1] (PUCS keeps an arrival with probability X[r]). Normalize first if needed.
- Text vectors (ChEMBL ECFP4, DeepLab): first line `rows dims`, then one line per vector: an id, then `dims` values.
- `.npz` (SureChEMBL, ZINC): an array called `vectors`, shape (N, dims).
- Quadtree files (`<set>_data_vectors.csv`, `<set>_query_vectors.csv`): despite the name, they have the same layout as the text vectors: a header line `rows dims`, then one line per vector with an id and the values separated by spaces. Each set has a data file and a query file.
- `.bin` (C/C++ timing programs): int32 rows, int32 cols, then float32 values, row-major.
- Ground truth (ChEMBL scripts): an `.npz` with arrays `gt_indices` and `gt_scores` (top 1000 per query). `chembl_ground_truth.npz` is made by `preprocessing/generate_ground_truth.py`.
- Each script reads one of these formats (see the table). If your data is in another format, convert it first.

## 2. Rules that matter
- Hash labels are the private randomness. Each vector needs its own label. A query and a database vector must never share a label (we use `db_<i>` and `q_<i>`), and the two vectors of a pair must differ. Two vectors with the same label always collide.
- Run Python with `PYTHONHASHSEED=0` to reproduce a run exactly (labels are hashed with Python's `hash()`).
- RAM: the arrival table has L x dimension x 100 float32 values (420 MB for L = 512 and 2048 dimensions), and building it peaks at about 2 GB. Both grow with L times the dimension.
- Hashing your own vectors (V and Q are N x d arrays, d = V.shape[1]):
```python
import numpy as np
from pucs.pucs_hasher import PUCSHasher   # run from the repo root
h = PUCSHasher(num_coordinates=d, num_hash_functions=512, max_arrivals=100, seed=42)
H_db = np.array([h.compute_all_hashes(v, f'db_{i}') for i, v in enumerate(V)])
H_q  = np.array([h.compute_all_hashes(q, f'q_{i}')  for i, q in enumerate(Q)])
```
- MIPS (FAISS) runs on 1 thread for a fair timing comparison. Keep that.
- The scripts do `from pucs_hasher import PUCSHasher` and add `/media/8TB-2/sai_pucs` to the Python path, where the lab machine keeps a copy of the hasher. In a fresh clone, run them from the repo root with `PYTHONPATH=pucs`, for example `PYTHONPATH=pucs python experiments/estimation/run_molecular_estimation.py`.
- Paths are hard-coded in most scripts (for example `/media/8TB-2/sai_pucs`).

## Datasets and the scripts that use them
| Dataset | Format | Scripts |
|---|---|---|
| ChEMBL Binary (ECFP4, 180,000 database vectors, 3,000 queries) | text vectors, plus ground truth `.npz` | `experiments/retrieval/run_chembl_baselines.py`, `experiments/retrieval/run_cws_recall.py`, `experiments/retrieval/run_all_queue.sh`, `experiments/retrieval/run_band_sweep.py`, `experiments/retrieval/run_recall_vs_hashes.py`, `experiments/estimation/run_chembl_scatter.py`, `experiments/estimation/run_deeplab_scatter.py`, `experiments/estimation/run_mae_vs_l.py`, `experiments/estimation/bias_by_hash.py`, `experiments/runtime/time_hashing.sh` |
| DeepLab (15,000 database vectors, 2,125 queries) | text vectors | `experiments/retrieval/run_deeplab_baselines.py`, `experiments/retrieval/run_all_queue.sh`, `experiments/retrieval/run_band_sweep.py`, `experiments/retrieval/run_recall_vs_hashes.py`, `experiments/estimation/run_deeplab_scatter.py`, `experiments/estimation/run_mae_vs_l.py`, `experiments/estimation/bias_by_hash.py`, `experiments/runtime/time_hashing.sh` |
| SureChEMBL and ZINC | `.npz` with a `vectors` array | `experiments/estimation/run_molecular_estimation.py`, `experiments/estimation/bias_molecular.py`, `preprocessing/sparsity_check.py`, `experiments/runtime/time_hashing.sh` |
| Quadtree sets (Cemetery and Sports, small and large) | quadtree files (header line, then id and values) | `experiments/retrieval/run_quadtree_baselines.py`, `experiments/retrieval/run_quadtree_pucs_lsh.py`, `experiments/retrieval/check_mips_small.py`, `experiments/retrieval/check_mips_sports.py`, `experiments/estimation/check_cws_formula.py`, `preprocessing/sparsity_check.py` |

## 3. Rebuttal experiments: what each script does and what to edit
| Script | What it does | What to edit for new data |
|---|---|---|
| `experiments/estimation/run_molecular_estimation.py` | PUCS vs CWS estimation error against exact J_prod, for random pairs and near-neighbour pairs. Reads `.npz`. Used for SureChEMBL and ZINC. | `SETS` (name and `.npz` path), the `sys.path.insert` line, and the environment variables `N_DB`, `N_Q`, `L`, `WORKERS`. The `.npz` needs at least `N_DB + N_Q` vectors: the first `N_DB` are the database and the next `N_Q` the queries. |
| `experiments/retrieval/run_quadtree_baselines.py` | MIPS (FAISS inner product, exact J_prod rerank) and the CWS estimation baseline on the quadtree sets. Reads CSV. | The dictionary on lines 5-12 (set name, data CSV, query CSV) and `N_DB, N_Q, K, L` on line 14 (100000, 1000, 10, 512). The FAISS dimension is taken from the data. |
| `experiments/retrieval/run_quadtree_pucs_lsh.py` | PUCS estimation and PUCS-LSH on the quadtree sets, bands (3,3), (3,5), (32,16), (64,8), (128,4). Reads CSV. Compare with the MIPS rows of `experiments/retrieval/run_quadtree_baselines.py`. | `SETS` (tag, name, database CSV, query CSV), `CACHE`, `N_DB`, `N_Q`. |
| `experiments/retrieval/run_chembl_baselines.py` | ChEMBL Binary: MIPS with exact J_prod rerank, and the CWS estimation baseline. | Lines 15-20: `BASE`, `DATA_FILE` (`chembl_ecfp4_vectors.txt`), `GT_FILE` (`chembl_ground_truth.npz`), `N_DB` (180000), `N_QUERIES` (3000), `K` (10). The vectors file needs at least `N_DB + N_QUERIES` vectors. The FAISS dimension is fixed at 2048 (line 65). It also writes `chembl_binary_<N_DB>.bin` for the CWS hashes. |
| `experiments/retrieval/run_deeplab_baselines.py` | The same baselines on DeepLab. | `BASE`, the DeepLab file path (line 14, hard-coded), `N_DB` (15000), `N_QUERIES` (2125), `K`. The script reads no ground-truth file. |
| `experiments/retrieval/run_cws_recall.py` | CWS-LSH recall on ChEMBL Binary (L = 512, 128 bands, 4 rows). | `BASE`, the vectors file (line 23, `chembl_ecfp4_vectors.txt`), the ground-truth file (line 128, `chembl_ground_truth.npz`), `N_DB` (180000), `N_Q` (3000), `K`, `L` (512). |
| `experiments/retrieval/check_mips_small.py`, `experiments/retrieval/check_mips_sports.py` | How well inner-product search finds the true J_prod neighbours on the quadtree sets. | The dictionary at the top of each file (lines 3-4): set name and file-name prefix; the script adds `_data_vectors.csv` and `_query_vectors.csv`. It uses the first 20000 database vectors and 20 queries (the numbers in the two `load(...)` calls). It prints, for the true top 10 by J_prod: how many are in the top 100 by inner product, their median inner-product rank, the correlation, and the number of ties. |
| `experiments/estimation/check_cws_formula.py` | Tests the CWS sampler with and without the e^r factor against J_wt and J_prod. | The dictionary on lines 3-4: set name and CSV path (Cemetery small and Sports large). |
| `preprocessing/sparsity_check.py` | Non-zeros per vector, non-zero ratio, mean non-zero value. | `B`, `SM`, `LG` and the dataset list (lines 6-12). `.npz` files need an array called `vectors`. The sample size is the first argument, default 20000: `python preprocessing/sparsity_check.py 20000`. |
| `experiments/runtime/time_hashing.sh` | Single-thread hashing time (ms per vector) of PUCS sorted, PUCS plain, CWS and Chum: 10,000 vectors, L = 512, seed 42. | Write each dataset as `<name>_10000.bin`, edit the dataset list in the `for` loop, build the programs (below), run it. |
| `experiments/runtime/speedup/compare.py` | Raja's plain Python PUCS (`experiments/runtime/speedup/pucs_baseline.py`) against the sorted early-stopping version (`experiments/runtime/speedup/pucs_sorted.py`): identical hashes, arrivals checked. | The `CONFIG` dict in `experiments/runtime/speedup/pucs_baseline.py` (line 19) and in `experiments/runtime/speedup/pucs_sorted.py` (line 16): dimension, hashes, pairs, arrivals, seeds. Run: `cd experiments/runtime/speedup && python compare.py`. |
| `experiments/estimation/bias_by_hash.py` | Per-hash-function bias test on ChEMBL Binary and DeepLab: shows the small negative mean error is seed noise. Needs saved hash files for L = 128, 256, 512. | `BASE` and the `run(...)` calls at the bottom (lines 47-50): the vectors file and the three `.npy` hash files per dataset. |
| `experiments/estimation/bias_molecular.py` | The same check on SureChEMBL and ZINC with three seeds. Imports `experiments/estimation/run_molecular_estimation.py` and uses its `N_DB`, `N_Q` and `.npz` paths. | The `SEEDS` environment variable (default `42,1,2`) and the settings of `experiments/estimation/run_molecular_estimation.py`. |

Build the timing programs (run `experiments/runtime/time_hashing.sh` from the folder that holds the built programs and the `.bin` files): `gcc -O2 -o pucs_sequential baselines/pucs_sequential.c -lm` (same for `cws_sequential` and `chum_sequential`) and `g++ -O2 -std=c++17 -o pucs_hasher_sorted pucs/pucs_hasher_sorted.cpp`.

## What to know before using new data
- `run_molecular_estimation.py` was tested on a small new `.npz` (600 random vectors, 256 dimensions); it ran after changing only the file path in `SETS`. The other scripts have not been tested on new data.
- Each script reads one input format (see the table in section 3). Convert your data to that format first.
- `run_chembl_baselines.py` and `run_cws_recall.py` need a ChEMBL ground-truth `.npz` (see section 1). `run_deeplab_baselines.py` reads no ground-truth file.
- `run_quadtree_pucs_lsh.py` reads only the quadtree layout (a header line, then an id and the values on each line, separated by spaces). To use it on other data, write your vectors in that layout.
- Most scripts have hard-coded paths and sizes (see the appendix).
- The polygon experiments (Cemetery, Parks, Sports, Lakes figures) are not in this repository.

## 4. Known issues
- The CWS rows in Experiment 2 of `experiments/retrieval/run_chembl_baselines.py` and in `experiments/retrieval/run_deeplab_baselines.py` compare exact J_wt with J_prod, not CWS estimates. The rebuttal already corrected this. Use `experiments/retrieval/run_quadtree_baselines.py` or `experiments/estimation/run_molecular_estimation.py` for CWS estimates.
- `experiments/retrieval/run_quadtree_pucs_lsh.py` is the rebuttal's PUCS-LSH script and reads quadtree-style CSVs. The ChEMBL PUCS-LSH row came from the July band sweep (`experiments/retrieval/run_band_sweep.py`).
- `experiments/retrieval/run_band_sweep.py` also runs a ChEMBL Float case (`chembl_norm_hashes_512.npy`, line 129) that `experiments/retrieval/run_all_queue.sh` no longer makes. Remove that call if you do not have the file.
- `run_deeplab_scatter.py`, `run_mae_vs_l.py`, `run_deeplab_baselines.py`, `run_band_sweep.py` and `run_all_queue.sh` read the DeepLab vectors from `/home/ssmhp/Jprod/deeplab_vectors_8x8.txt`. Change that path to where you keep the file.
- Timings vary by about 10% between runs. Report the median of several runs. The sorted C++ program is the early-stopping implementation. Plain PUCS is about as fast as CWS on the molecular sets.
- Python early stopping gives bit-identical hashes (`experiments/runtime/speedup/compare.py`). In C++ the sorted and plain versions give the same distribution, not the same values.
- The DeepLab hash files for L = 128, 256, 512 were generated in separate runs, so they are not nested.

## 5. Original paper figures (July work, not part of the rebuttal)
Preprocessing: `preprocessing/generate_chembl_ecfp4.py`, `preprocessing/generate_ground_truth.py`, `preprocessing/extract_deeplab_grid.py`.
Hashing: `pucs/pucs_hasher_mp.py` hashes database row i with label `db_<i>`. `experiments/retrieval/run_all_queue.sh` hashes ChEMBL Binary and DeepLab and runs the recall experiments (steps 5 and 6 write the recall `.npz` files).
Figures and tables:
- Fig 13: `experiments/estimation/run_chembl_scatter.py` (reads `chembl_binary_hashes_128.npy` and `_512.npy`)
- Fig 16: `experiments/estimation/run_deeplab_scatter.py` (ChEMBL Binary and DeepLab hash files, L = 128 and 512)
- Fig 17: `experiments/estimation/run_mae_vs_l.py` (hash files for L = 128, 256, 512, ChEMBL Binary and DeepLab)
- Fig 18: `experiments/retrieval/run_recall_vs_hashes.py` (plots the saved files `results/<dataset>/recall/<dataset>_recall_L<l>.npz`)
- Fig 19: `experiments/retrieval/run_band_sweep.py`, `experiments/retrieval/run_band_sweep_plot.py`, `experiments/retrieval/run_qps.py` (`experiments/retrieval/run_qps.py` plots and writes `qps_vs_recall_final.png`; see appendix for its inputs)
- Table 9: `experiments/runtime/measure_indexing_time.py`, `experiments/runtime/generate_paper_artifacts.py`, `experiments/runtime/make_table_png.py` (no log was saved for Table 9)
For new data, regenerate the hash files with `pucs/pucs_hasher_mp.py` first. The hash file names in these scripts are fixed (for example `chembl_binary_hashes_512.npy`, `deeplab_hashes_512_fixed.npy`); keep the row order equal to the vector order.


## Appendix: paths and parameters in each script (auto-extracted; edit these for new data)

### `experiments/estimation/bias_by_hash.py`
```
2: BASE = '/media/8TB-2/sai_pucs'
3: N_PAIRS, SEED = 10000, 42
31: ia = rng.integers(0, n_items, N_PAIRS)
32: ib = rng.integers(0, n_items, N_PAIRS)
49: run('DeepLab', [f'{BASE}/deeplab_vectors_8x8.txt', '/media/8TB-2/pucs_drive/data/deeplab_vectors_8x8.txt'],
```

### `experiments/estimation/bias_molecular.py`
```
3: sys.path.insert(0, '/media/8TB-2/sai_pucs')
7: SEEDS = [int(s) for s in os.environ.get('SEEDS', '42,1,2').split(',')]
26: D = V[:rme.N_DB].astype(np.float32); Q = V[rme.N_DB:rme.N_DB + rme.N_Q].astype(np.float32); del V
28: ia = rng.choice(len(D), rme.N_Q, replace=False); ib = rng.choice(len(D), rme.N_Q, replace=False)
37: X = np.vstack([A1, B1, A2, B2]); n = rme.N_Q
```

### `experiments/estimation/check_cws_formula.py`
```
3: 'Cemetery small': '/media/8TB-3/unweighted_vectors_small/cemetery_data_vectors.csv',
4: 'Sports large':   '/media/8TB-4/asbmr/norm_quad_vectors/sports_data_vectors.csv',
```

### `experiments/estimation/run_chembl_scatter.py`
```
83: BASE = '/media/8TB-2/sai_pucs'
```

### `experiments/estimation/run_deeplab_scatter.py`
```
73: vectors_path='/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
74: hash_files={128: '/media/8TB-2/sai_pucs/chembl_binary_hashes_128.npy',
75: 512: '/media/8TB-2/sai_pucs/chembl_binary_hashes_512.npy'},
78: output_file='/media/8TB-2/sai_pucs/results/chembl_binary/correlation/chembl_binary_scatter.png',
82: vectors_path='/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
83: hash_files={128: '/media/8TB-2/sai_pucs/deeplab_hashes_128_fixed.npy',
84: 512: '/media/8TB-2/sai_pucs/deeplab_hashes_512_fixed.npy'},
87: output_file='/media/8TB-2/sai_pucs/results/deeplab/correlation/deeplab_scatter.png',
```

### `experiments/estimation/run_mae_vs_l.py`
```
7: N_PAIRS  = 10000
9: BASE     = '/media/8TB-2/sai_pucs'
35: idx_a = rng.integers(0, n_items, N_PAIRS)
36: idx_b = rng.integers(0, n_items, N_PAIRS)
65: vecs_dl, dim_dl = load_vectors('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt')
```

### `experiments/estimation/run_molecular_estimation.py`
```
6: sys.path.insert(0, '/media/8TB-2/sai_pucs')
10: ('SureChEMBL', '/media/8TB-2/surechemblBIG_database.npz'),
11: ('ZINC',       '/media/8TB-2/zincoBIG_database.npz'),
13: N_DB    = int(os.environ.get('N_DB', 100000))
14: N_Q     = int(os.environ.get('N_Q', 1000))
15: L       = int(os.environ.get('L', 512))
16: WORKERS = int(os.environ.get('WORKERS', 48))
88: D = V[:N_DB].astype(np.float32); Q = V[N_DB:N_DB+N_Q].astype(np.float32)
93: ia = rng.choice(len(D), N_Q, replace=False); ib = rng.choice(len(D), N_Q, replace=False)
108: n = N_Q
```

### `experiments/retrieval/check_mips_small.py`
```
3: 'Cemetery small': '/media/8TB-3/unweighted_vectors_small/cemetery',
4: 'Cemetery large': '/media/8TB-4/asbmr/norm_quad_vectors/cemetery',
```

### `experiments/retrieval/check_mips_sports.py`
```
3: 'Sports small': '/media/8TB-3/unweighted_vectors_small/sports',
4: 'Sports large': '/media/8TB-4/asbmr/norm_quad_vectors/sports',
```

### `experiments/retrieval/run_all_queue.sh`
```
8: sys.path.insert(0, '/media/8TB-2/sai_pucs')
11: with open('/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt') as f:
21: output_file=f'/media/8TB-2/sai_pucs/chembl_binary_hashes_{n_hashes}.npy')
29: sys.path.insert(0, '/media/8TB-2/sai_pucs')
32: with open('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt') as f:
42: output_file=f'/media/8TB-2/sai_pucs/deeplab_hashes_{n_hashes}_fixed.npy')
50: local N_QUERIES=$3
59: sys.path.insert(0, '/media/8TB-2/sai_pucs')
70: q  = vectors[$DB_SIZE:$DB_SIZE+$N_QUERIES]
119: /media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt \
```

### `experiments/retrieval/run_band_sweep.py`
```
2: sys.path.insert(0, '/media/8TB-2/sai_pucs')
118: np.savez(f'/media/8TB-2/sai_pucs/results/band_sweep_{name.replace(" ","_")}.npz',
124: 'ChEMBL Binary', '/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
125: '/media/8TB-2/sai_pucs/chembl_binary_hashes_512.npy', n_queries=3000)
128: 'ChEMBL Float', '/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt',
129: '/media/8TB-2/sai_pucs/chembl_norm_hashes_512.npy', n_queries=3000)
132: 'DeepLab', '/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
133: '/media/8TB-2/sai_pucs/deeplab_hashes_512_fixed.npy', n_queries=2125)
```

### `experiments/retrieval/run_band_sweep_plot.py`
```
9: 'ChEMBL Binary': '/media/8TB-2/sai_pucs/results/band_sweep_ChEMBL_Binary.npz',
10: 'ChEMBL Float': '/media/8TB-2/sai_pucs/results/band_sweep_ChEMBL_Float.npz',
11: 'DeepLab': '/media/8TB-2/sai_pucs/results/band_sweep_DeepLab.npz',
48: plt.savefig('/media/8TB-2/sai_pucs/results/band_sweep_all_datasets.png', dpi=300, bbox_inches='tight')
49: print("Saved to /media/8TB-2/sai_pucs/results/band_sweep_all_datasets.png")
```

### `experiments/retrieval/run_chembl_baselines.py`
```
13: sys.path.insert(0, '/media/8TB-2/sai_pucs')
15: BASE = '/media/8TB-2/sai_pucs'
18: N_DB      = 180000
19: N_QUERIES = 3000   # use 3k queries for speed
27: for _ in range(N_DB + N_QUERIES):
31: db_vecs    = np.stack(vecs[:N_DB])
32: query_vecs = np.stack(vecs[N_DB:N_DB+N_QUERIES])
37: gt_indices = gt['gt_indices'][:N_QUERIES]  # (N_QUERIES, 1000)
38: gt_scores  = gt['gt_scores'][:N_QUERIES]
78: for i in range(N_QUERIES):
```

### `experiments/retrieval/run_cws_recall.py`
```
10: sys.path.insert(0, '/media/8TB-2/sai_pucs')
12: BASE   = '/media/8TB-2/sai_pucs'
13: N_DB   = 180000
14: N_Q    = 3000
25: for _ in range(N_DB + N_Q):
28: db_vecs    = np.stack(vecs[:N_DB])
29: query_vecs = np.stack(vecs[N_DB:N_DB+N_Q])
73: db_sigs = np.zeros((N_DB, L), dtype=np.int32)
74: q_sigs  = np.zeros((N_Q,  L), dtype=np.int32)
92: for i in range(N_DB):
```

### `experiments/retrieval/run_deeplab_baselines.py`
```
5: sys.path.insert(0, '/media/8TB-2/sai_pucs')
7: BASE = '/media/8TB-2/sai_pucs'
8: N_DB = 15000
9: N_QUERIES = 2125
14: with open('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt') as f:
20: db_vecs    = np.stack(vecs[:N_DB])
21: query_vecs = np.stack(vecs[N_DB:N_DB+N_QUERIES])
36: for i in range(0, N_QUERIES, batch):
62: for i in range(N_QUERIES):
73: f"QPS={N_QUERIES/t:.1f} time={t*1000/N_QUERIES:.2f}ms/q")
```

### `experiments/retrieval/run_qps.py`
```
6: BASE = '/media/8TB-2/sai_pucs'
```

### `experiments/retrieval/run_quadtree_baselines.py`
```
5: 'Cemetery small (244)':  ('/media/8TB-3/unweighted_vectors_small/cemetery_data_vectors.csv',
6: '/media/8TB-3/unweighted_vectors_small/cemetery_query_vectors.csv'),
7: 'Sports small (238)':    ('/media/8TB-3/unweighted_vectors_small/sports_data_vectors.csv',
8: '/media/8TB-3/unweighted_vectors_small/sports_query_vectors.csv'),
9: 'Cemetery large (1144)': ('/media/8TB-4/asbmr/norm_quad_vectors/cemetery_data_vectors.csv',
10: '/media/8TB-4/asbmr/norm_quad_vectors/cemetery_query_vectors.csv'),
11: 'Sports large (1084)':   ('/media/8TB-4/asbmr/norm_quad_vectors/sports_data_vectors.csv',
12: '/media/8TB-4/asbmr/norm_quad_vectors/sports_query_vectors.csv'),
14: N_DB, N_Q, K, L = 100000, 1000, 10, 512
32: D, Q = load(dp, N_DB), load(qp, N_Q)
```

### `experiments/retrieval/run_quadtree_pucs_lsh.py`
```
4: sys.path.insert(0, '/media/8TB-2/sai_pucs')
7: BASE = '/media/8TB-2/sai_pucs'
10: SM, LG = '/media/8TB-3/unweighted_vectors_small/', '/media/8TB-4/asbmr/norm_quad_vectors/'
17: N_DB, N_Q, K, L, WORKERS = 100000, 1000, 10, 512, 48
74: want = sys.argv[1:]
79: D = load(dp, N_DB, f'{CACHE}/{tag}_D.npy'); Q = load(qp, N_Q, f'{CACHE}/{tag}_Q.npy')
102: for i in range(N_Q):
112: P = (D @ Q[i])[c] if len(c) > N_DB // 8 else D[c] @ Q[i]
117: f'candidates={np.mean(nc):.0f} ({np.mean(nc)/N_DB*100:.1f}% of DB) '
118: f'{t*1000/N_Q:.2f} ms/q QPS={N_Q/t:.0f} build={build_s:.1f}s', flush=True)
```

### `experiments/retrieval/run_recall_vs_hashes.py`
```
7: BASE = '/media/8TB-2/sai_pucs'
```

### `experiments/runtime/generate_paper_artifacts.py`
```
68: with open('/media/8TB-2/sai_pucs/paper_content_final.txt', 'w') as f:
71: print("Updated /media/8TB-2/sai_pucs/paper_content_final.txt successfully.")
112: out_table_path = '/media/8TB-2/sai_pucs/results/indexing_query_table.png'
```

### `experiments/runtime/make_table_png.py`
```
43: out_path = '/media/8TB-2/sai_pucs/results/indexing_query_table.png'
```

### `experiments/runtime/measure_indexing_time.py`
```
2: sys.path.insert(0, '/media/8TB-2/sai_pucs')
28: measure_indexing('/home/ssmhp/Jprod/deeplab_vectors_8x8.txt',
32: measure_indexing('/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt',
36: measure_indexing('/media/8TB-2/sai_pucs/chembl_morgan_vectors_norm.txt',
```

### `experiments/runtime/speedup/pucs_baseline.py`
```
108: with open('/media/8TB-4/asbmr/norm_quad_vectors/cemetery_data_vectors.csv') as f:
```

### `experiments/runtime/speedup/pucs_sorted.py`
```
113: with open('/media/8TB-4/asbmr/norm_quad_vectors/cemetery_data_vectors.csv') as f:
```

### `preprocessing/extract_deeplab_grid.py`
```
33: N_QUERIES  = 500
71: q   = vectors[N_DATABASE: N_DATABASE + N_QUERIES]
```

### `preprocessing/generate_chembl_ecfp4.py`
```
29: OUTPUT_DIR  = "/media/8TB-2/sai_pucs"
104: N_DB = 180_000
105: db   = vectors_arr[:N_DB]
106: q    = vectors_arr[N_DB:N_DB+100]
116: i, j = rng.integers(N_DB), rng.integers(N_DB)
122: sims = [jprod(q[qi], db[rng.integers(N_DB)]) for _ in range(5000)]
```

### `preprocessing/generate_ground_truth.py`
```
4: VECTORS_FILE      = "/media/8TB-2/sai_pucs/chembl_ecfp4_vectors.txt"
5: GROUND_TRUTH_FILE = "/media/8TB-2/sai_pucs/chembl_ground_truth.npz"
```

### `preprocessing/sparsity_check.py`
```
6: B  = '/media/8TB-2/sai_pucs/'
7: SM = '/media/8TB-3/unweighted_vectors_small/'
8: LG = '/media/8TB-4/asbmr/norm_quad_vectors/'
11: ('SureChEMBL',     '/media/8TB-2/surechemblBIG_database.npz'),
12: ('ZINC',           '/media/8TB-2/zincoBIG_database.npz'),
39: n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
```

### `pucs/pucs_hasher_mp.py`
```
50: sys.path.insert(0, '/media/8TB-2/sai_pucs')
```
