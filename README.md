# PUCS MinHash: experiment code

Code and scripts for the ChEMBL, DeepLab, SureChEMBL/ZINC and quadtree experiments in the PUCS MinHash paper and its rebuttal.
Not included: data files, compiled binaries, and the polygon (Cemetery/Parks/Sports/Lakes) experiments of the paper, which were not run from this code (TODO: name who ran them).

## Setup
- Python 3 with numpy, matplotlib, faiss, rdkit (ChEMBL preprocessing). TODO: add exact versions (`pip freeze`).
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
- `run_deeplab_baselines.py`, `run_quadtree_baselines.py`: the same baselines on DeepLab and the quadtree sets (TODO: confirm).
- `run_quadtree_pucs_lsh.py`: PUCS estimation and LSH on the four quadtree sets (Cemetery and Sports, small and large), 100,000 database vectors, 1,000 queries, L = 512, band configurations (3,3), (3,5), (32,16), (64,8), (128,4).
- `run_molecular_estimation.py`: PUCS vs CWS estimation on SureChEMBL and ZINC (L = 512, first 100,000 vectors as database, 1,000 pairs). Environment variables: N_DB, N_Q, L, WORKERS.
- `run_timing_v2.py`: hashing time of PUCS, CWS (C programs) and Chum (external, see below).
- `sparsity_check.py`: non-zeros per vector, non-zero ratio, mean non-zero value. Sample sizes: first 20,000 vectors (quadtree sets, DeepLab), 100,000 (SureChEMBL, ZINC), 180,000 (ChEMBL).
- `check_cws_formula.py`: tests the CWS sampler with and without the e^r factor against J_wt and J_prod.
- `check_mips_small.py`, `check_mips_sports.py`: how well inner-product search finds the true J_prod neighbours on the quadtree sets.
- `speedup/`: `pucs_baseline.py`, `pucs_sorted.py`, `compare.py`, the sorted early-stopping speedup (identical hashes, fewer arrivals checked). TODO: add the author.

## Data (not included)
- ChEMBL (release 33), downloaded from the ChEMBL FTP server.
- Pascal VOC 2012.
- SureChEMBL and ZINC20 databases and queries, as `.npz` files with a `vectors` array. TODO: source.
- Quadtree vectors of the polygon sets (Cemetery, Sports): CSV files, first column is an id. TODO: source and size.
- Chum LSH baseline: the external `chumlshmpi` program (not ours), used by `run_timing_v2.py`.
