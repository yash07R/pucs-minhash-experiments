# PUCS MinHash: experiment code

Code and scripts for the ChEMBL, DeepLab, SureChEMBL/ZINC and quadtree experiments in the PUCS MinHash paper and its rebuttal.
Not included: data files, compiled binaries, and the polygon (Cemetery/Parks/Sports/Lakes) experiments of the paper, which were not run from this code.

## Setup
- Python 3 with numpy, matplotlib, faiss, rdkit (ChEMBL preprocessing). Tested with Python 3.11.7, numpy 1.26.4, scipy 1.11.4, pandas 2.1.4, matplotlib 3.8.0 and faiss-cpu 1.15.1. Re-running reproduces Figs 13, 16 and 17 pixel for pixel.
- C compiler (gcc) for the sequential programs:
  `gcc -O2 -o pucs_sequential pucs_sequential.c -lm`
  `gcc -O2 -o cws_sequential cws_sequential.c -lm`
- All scripts have the original paths written in (`/media/8TB-2/sai_pucs`, ...). Change `BASE` and the dataset paths at the top of each script.
- PUCS uniforms are seeded with Python's `hash()`. Run with `PYTHONHASHSEED=0` to get identical numbers on every run.

## Core PUCS code
- `pucs_hasher.py`: `PUCSHasher`, the PUCS hash for one vector (unique seed per hash function).
- `pucs_hasher_mp.py`: `hash_database_multiprocess`, multiprocessing version used to hash whole databases.
- `pucs_sequential.c`, `cws_sequential.c`: sequential C versions of PUCS and CWS.
  Usage: `./pucs_sequential <vectors.bin> <num_hashes> <seed>`.
  `.bin` format: two int32 values (rows, dims), then the float32 matrix.

## Paper figures
| Paper item | Script |
|---|---|
| Fig 13, ChEMBL ECFP4 binary scatter | `run_scatter_final.py` (the ChEMBL Float block at the end is not used in the paper) |
| Fig 16, DeepLab scatter | `run_correlation_binary_deeplab_fast.py` |
| Fig 17, MAE and correlation vs L | `run_mae_vs_l_v2.py` |
| Fig 18, linear-search recall vs L | `run_recall_vs_hashes_v2.py` (data from `run_all_queue.sh`) |
| Fig 19, QPS vs recall | `run_qps_v2.py` (numbers from `run_band_sweep.py`, plot in `run_band_sweep_plot.py`) |
| Table 9, indexing and query time | `measure_indexing_time.py`, `generate_paper_artifacts.py`, `make_table_png.py` |

`run_all_queue.sh` hashes ChEMBL Binary (180,000 vectors) and DeepLab (15,000 vectors) at several signature lengths and runs the recall experiment.
`rerun_without_float.sh` only writes `run_mae_vs_l_v2.py`, `run_recall_vs_hashes_v2.py` and `run_qps_v2.py`; run them afterwards with `python3`.
Figs 14, 15 (SureChEMBL/ZINC20) and the polygon figures are not produced by this code.

## Preprocessing
- `generate_chembl_ecfp4.py`: ChEMBL molecules to ECFP4 binary fingerprints (radius 2, 2048 bits, RDKit).
- `generate_ground_truth.py`: exact J_prod top-1000 neighbours for ChEMBL (180,000 database vectors).
- `extract_deeplab_grid.py`: Pascal VOC 2012 images through DeepLab v3, 8x8 grid pooling, 21 classes, 1344 dimensions.

## Rebuttal experiments
- `run_baselines.py`: ChEMBL Binary, FAISS inner-product (MIPS) search with exact J_prod reranking, and the CWS estimation baseline.
- `run_cws_recall.py`: CWS LSH recall on ChEMBL Binary (L = 512, 128 bands, 4 rows).
- `run_deeplab_baselines.py`, `run_quadtree_baselines.py`: the same baselines on DeepLab and the quadtree sets.
- `run_quadtree_pucs_lsh.py`: PUCS estimation and LSH on the four quadtree sets (Cemetery and Sports, small and large), 100,000 database vectors, 1,000 queries, L = 512, band configurations (3,3), (3,5), (32,16), (64,8), (128,4).
- `run_molecular_estimation.py`: PUCS vs CWS estimation on SureChEMBL and ZINC (L = 512, first 100,000 vectors as database, 1,000 pairs). Environment variables: N_DB, N_Q, L, WORKERS.
- `run_timing_v2.py`: hashing time of PUCS, CWS (C programs) and Chum (external, see below).
- `sparsity_check.py`: non-zeros per vector, non-zero ratio, mean non-zero value. Sample sizes: first 20,000 vectors (quadtree sets, DeepLab), 100,000 (SureChEMBL, ZINC), 180,000 (ChEMBL).
- `check_cws_formula.py`: tests the CWS sampler with and without the e^r factor against J_wt and J_prod.
- `check_mips_small.py`, `check_mips_sports.py`: how well inner-product search finds the true J_prod neighbours on the quadtree sets.
- `speedup/`: `pucs_baseline.py`, `pucs_sorted.py`, `compare.py`, the sorted early-stopping speedup (identical hashes, fewer arrivals checked).

## Data (not included)
- ChEMBL (release 33), downloaded from the ChEMBL FTP server.
- Pascal VOC 2012.
- SureChEMBL and ZINC20 databases and queries, as `.npz` files with a `vectors` array.
- Quadtree vectors of the polygon sets (Cemetery, Sports): CSV files, first column is an id. About 2.5 GB for the small sets and 11.3 GB for the large sets.
- Chum LSH baseline: the external `chumlshmpi` program (not ours), used by `run_timing_v2.py`.

## Hashing time (rebuttal table)
`time_hashing.sh` times single-thread hashing (10,000 vectors, L=512, seed 42) of PUCS with
early stopping (`pucs_hasher_sorted`), plain PUCS (`pucs_sequential`), CWS (`cws_sequential`)
and Chum (`chum_sequential`). Input files are `<dataset>_10000.bin` (int32 rows, int32 cols,
then float32 row-major). Build: `g++ -O2 -std=c++17 -o pucs_hasher_sorted pucs_hasher_sorted.cpp`,
and `gcc -O2 -o X X.c -lm` for each `.c` file.

Our run (ms per vector): ChEMBL 0.79 / 1.25 / 1.24 / 0.67, SureChEMBL 0.80 / 1.21 / 1.14 / 0.66,
ZINC 0.87 / 1.28 / 1.31 / 0.67, DeepLab 2.67 / 4.84 / 9.91 / 0.61
(PUCS-sorted / PUCS-plain / CWS / Chum). Timings vary by about 10% between runs.

Notes:
- The timing programs discard the hashes and use one label for all vectors. The paper's hash files
  come from the Python code (`pucs_hasher_mp.py`, run by `run_all_queue.sh`).
- Early stopping does not change the hash in Python: `speedup/compare.py` gives 240000/240000
  identical hashes (226.7x fewer arrivals checked, but only 1.1x faster in Python).
- In C++ the coins are drawn from a stream in visiting order, so `pucs_hasher.cpp` (plain) and
  `pucs_hasher_sorted.cpp` give different values for the same seed (19.8% of DeepLab hash values differ),
  but the same distribution. With a separate seed per vector (`*_dump.cpp`, seed i*1009), both estimate
  J_prod equally well on 5000 DeepLab pairs at L=512: plain MAE 0.0154, bias +0.0019, r 0.9960;
  sorted MAE 0.0157, bias +0.0016, r 0.9956.
- `pucs_sequential.c` is the plain timing baseline; `pucs_hasher.cpp` is the C++ port of the Python hasher.
- Bias: the small negative mean error is seed noise (`bias_by_hash.py`, `bias_molecular.py`).
- Python hashes labels with `hash()`. Use `PYTHONHASHSEED=0` to reproduce hash files exactly.
- The DeepLab hash files for L=128, 256 and 512 were made in separate runs, so they are not nested.
- Several scripts hard-code `/media/8TB-2/sai_pucs`; change `BASE`.
- The CWS parts of `run_baselines.py` (Experiment 2) and `run_deeplab_baselines.py` compare exact
  J_wt with J_prod, not CWS estimates.
- ChEMBL Float is not in the paper.
