# PUCS MinHash

Experiment code for **PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation** (KDD 2027, Research Track).

PUCS is a MinHash-style sketch for the Product Jaccard index of vectors in [0,1]^d,

```
J_prod(A, B) = Σ_i A_i B_i / Σ_i (A_i + B_i − A_i B_i).
```

Each coordinate carries a unit-rate Poisson arrival stream shared by all vectors. A vector keeps each arrival in coordinate *i* with probability equal to its value there, and its hash is its earliest kept arrival. Two distinct vectors receive the same hash with probability J_prod(A, B), so the fraction of matching hashes estimates J_prod and the signatures can be banded for LSH. On binary vectors PUCS is classical MinHash.

> **Status.** This is the research code used for the paper and the rebuttal. The scripts still contain the absolute data paths of the machine they ran on (see [Notes](#notes)). A cleaned-up release will follow with the camera-ready version.

## Repository layout

```
pucs/                     PUCS implementations
  pucs_hasher.py            PUCSHasher: vectorised Python hasher used for all hash files
  pucs_hasher_mp.py         hash_database_multiprocess: hashes a whole database in parallel
  pucs_hasher_sorted.cpp    C++ hasher with largest-weight-first early stopping (timing)
baselines/                Sequential C programs used for hashing-time comparisons
  cws_sequential.c          Consistent Weighted Sampling (Manasse et al. 2010; Ioffe 2010)
  chum_sequential.c         Chum MinHash (Chum et al. 2008)
  pucs_sequential.c         one exponential arrival per coordinate (see Notes)
preprocessing/            Building the datasets
  generate_chembl_ecfp4.py  ChEMBL molecules → ECFP4 fingerprints (radius 2, 2048 bits)
  extract_deeplab_grid.py   Pascal VOC 2012 → DeepLab v3, 8×8 grid pooling, 1344 dims
  generate_ground_truth.py  exact J_prod top-1000 neighbours for ChEMBL
experiments/
  submission/               figures and tables of the submitted paper
  rebuttal/                 experiments added during the review
    speedup/                sorted early stopping vs baseline (identical hashes)
```

## Setup

Python 3.11 with the packages in `requirements.txt` (tested: numpy 1.26.4, matplotlib 3.8.0, faiss-cpu 1.15.1). The preprocessing scripts also need RDKit, chembl_downloader, PyTorch, torchvision, Pillow and tqdm.

```bash
pip install -r requirements.txt
```

Build the C and C++ programs:

```bash
g++ -O2 -std=c++17 -o pucs_hasher_sorted pucs/pucs_hasher_sorted.cpp
gcc -O2 -o cws_sequential  baselines/cws_sequential.c  -lm
gcc -O2 -o chum_sequential baselines/chum_sequential.c -lm
gcc -O2 -o pucs_sequential baselines/pucs_sequential.c -lm
```

They read a binary file of two int32 values (rows, columns) followed by the float32 matrix in row-major order.

## Using the hasher

```python
import numpy as np
from pucs.pucs_hasher import PUCSHasher

d, L = 256, 256
hasher = PUCSHasher(num_coordinates=d, num_hash_functions=L, seed=42)

a = np.random.rand(d) * (np.random.rand(d) < 0.3)
b = np.where(np.random.rand(d) < 0.7, a, np.random.rand(d) * (np.random.rand(d) < 0.3))
ha = np.array(hasher.compute_all_hashes(a, "a"))   # one label per vector
hb = np.array(hasher.compute_all_hashes(b, "b"))

estimate = np.mean(ha == hb)                        # ≈ J_prod(a, b)
exact = a @ b / (a.sum() + b.sum() - a @ b)
```

Run this from the repository root. The hasher precomputes L × d × `max_arrivals` arrival times as float32 (26 MB here, 420 MB for d = 2048 and L = 512). Arrival times are shared through `seed`. Each vector's acceptance variables are seeded from its label, so give every vector its own label. Labels are hashed with Python's `hash()`; set `PYTHONHASHSEED=0` to reproduce hash files exactly.

## Reproducing the results

Figure and table numbers follow the submitted version.

**Submitted paper** (`experiments/submission/`)

| Result | Script |
|---|---|
| Fig. 13, ChEMBL ECFP4 estimation scatter | `run_chembl_scatter.py` |
| Fig. 16, DeepLab estimation scatter | `run_deeplab_scatter.py` |
| Fig. 17, MAE and correlation vs signature length | `run_mae_vs_l.py` |
| Fig. 18, linear-search recall vs signature length | `run_recall_vs_hashes.py` (data from `run_all_queue.sh`) |
| Fig. 19, queries/s vs recall | `run_qps.py` (numbers from `run_band_sweep.py`, plot in `run_band_sweep_plot.py`) |
| Table 9, indexing and query time | `measure_indexing_time.py`, `generate_paper_artifacts.py`, `make_table_png.py` |

`run_all_queue.sh` hashes ChEMBL (180,000 vectors) and DeepLab (15,000 vectors) at L = 128, 256, 512 and runs the recall experiment. Figs. 14–15 (SureChEMBL, ZINC) and the polygon experiments (Cemetery, Parks, Sports, Lakes) were not produced by this code.

**Rebuttal** (`experiments/rebuttal/`)

| Experiment | Script |
|---|---|
| MIPS (FAISS inner product) with exact J_prod reranking, ChEMBL | `run_baselines.py` |
| Same baselines on DeepLab and the quadtree sets | `run_deeplab_baselines.py`, `run_quadtree_baselines.py` |
| PUCS estimation and LSH on the quadtree sets (100,000 database vectors, 1,000 queries, L = 512, bands (3,3) to (128,4)) | `run_quadtree_pucs_lsh.py` |
| CWS-LSH recall on ChEMBL (L = 512, 128 bands × 4 rows) | `run_cws_recall.py` |
| PUCS vs CWS estimation on SureChEMBL and ZINC | `run_molecular_estimation.py` (env: `N_DB`, `N_Q`, `L`, `WORKERS`) |
| Hashing time of PUCS, CWS and Chum | `time_hashing.sh` |
| Sparsity and weight statistics per dataset | `sparsity_check.py` |
| Mean estimation error across seeds and hash counts | `bias_by_hash.py`, `bias_molecular.py` |
| Inner-product search vs true J_prod neighbours | `check_mips_small.py`, `check_mips_sports.py` |
| CWS sampler with and without the e^r factor | `check_cws_formula.py` |
| Early stopping gives identical hashes with fewer arrivals | `speedup/compare.py` |

## Hashing time

`experiments/rebuttal/time_hashing.sh` times single-thread hashing of 10,000 vectors at L = 512 (seed 42), with the compiled programs and `<dataset>_10000.bin` files in the working directory.

| ms per vector | PUCS (sorted) | CWS | Chum |
|---|---|---|---|
| ChEMBL | 0.79 | 1.24 | 0.67 |
| SureChEMBL | 0.80 | 1.14 | 0.66 |
| ZINC | 0.87 | 1.31 | 0.67 |
| DeepLab | 2.67 | 9.91 | 0.61 |

Timings vary by about 10% between runs.

## Data

Not included in the repository:

- ChEMBL release 33 (ChEMBL FTP server), converted with `preprocessing/generate_chembl_ecfp4.py`.
- Pascal VOC 2012, converted with `preprocessing/extract_deeplab_grid.py`.
- SureChEMBL and ZINC20 databases and queries, as `.npz` files with a `vectors` array.
- Quadtree vectors of the polygon sets (Cemetery, Sports): CSV files whose first column is an id; about 2.5 GB (small sets) and 11.3 GB (large sets).

## Notes

- **Paths.** Scripts use absolute paths of the original machine (`/media/8TB-2/sai_pucs`, ...), and most add that directory to `sys.path` to import `pucs_hasher`. Change these paths at the top of each script, or put `pucs/` on `PYTHONPATH`.
- **Timing programs.** They discard the hashes and use one seed for every vector, which is enough for timing but does not give PUCS collision probabilities. The hash files used for accuracy and recall come from the Python code.
- **`pucs_sequential.c`** draws one exponential arrival per coordinate with rate equal to the weight, without thinning (the same formula as Chum MinHash). It is a timing reference, not the PUCS hasher.
- **Arrival cap.** The Python and C++ hashers generate at most `max_arrivals = 100` arrivals per coordinate.
- **Early stopping.** In Python it returns the same hashes as the baseline (`speedup/compare.py`: 240,000 of 240,000). In C++ the coins are drawn in visiting order, so sorted and unsorted runs give different values with the same distribution.
- The small negative mean error on SureChEMBL and ZINC varies with the seed (`bias_by_hash.py`, `bias_molecular.py`).
- The DeepLab hash files for L = 128, 256 and 512 come from separate runs, so they are not nested.
- The CWS parts of `run_baselines.py` (experiment 2) and `run_deeplab_baselines.py` compare exact J_wt with J_prod, not CWS estimates.

## Citation

```bibtex
@inproceedings{sunkara2027pucs,
  title     = {{PUCS} MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation},
  author    = {Sunkara, Raja and Subedi, Alima and Pokharel, Sankalpa and Sathinapalli, Sai Yashwanth Rohith and Durowoju, Oluwadamilola and Puri, Satish},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027},
  note      = {To appear}
}
```
