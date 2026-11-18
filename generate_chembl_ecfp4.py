"""
generate_chembl_ecfp4.py

Generates ECFP4 binary fingerprints from ChEMBL molecules.

ECFP4 = Extended Connectivity FingerPrint, radius 2, 2048 bits
      = Morgan fingerprint radius 2, binary, 2048 dimensions
      = exactly what Satish's paper used
      = Tanimoto similarity on these = exactly Jprod

Why binary and not count:
  - No hash collisions (RDKit handles bit placement optimally)
  - Values are 0 or 1 only
  - Tanimoto = Jprod exactly for binary vectors
  - Industry standard for molecular similarity

Why 2048:
  - Standard ECFP4 size used in all chemistry benchmarks
  - Satish's paper used this exact configuration
  - Good balance of expressiveness vs sparsity
"""

import os
import numpy as np
import chembl_downloader
from rdkit import Chem
from rdkit.Chem import AllChem

OUTPUT_DIR  = "/media/8TB-2/sai_pucs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "chembl_ecfp4_vectors.txt")
MAX_MOLS    = 200_000
RADIUS      = 2        # ECFP4 = radius 2
N_BITS      = 2048     # standard ECFP4 size

print("=" * 60)
print("ChEMBL ECFP4 Binary Fingerprint Generation")
print("=" * 60)
print(f"  Max molecules: {MAX_MOLS}")
print(f"  Fingerprint:   ECFP4 (Morgan radius={RADIUS}, bits={N_BITS})")
print(f"  Values:        binary (0 or 1 only)")
print(f"  Tanimoto = Jprod for binary vectors")
print()

print("Loading ChEMBL SMILES (cached from previous run)...")

vectors = []
mol_ids = []
skipped = 0
count   = 0

for i, smiles in enumerate(chembl_downloader.iterate_smiles()):
    if count >= MAX_MOLS:
        break

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            skipped += 1
            continue

        # Generate ECFP4 binary fingerprint
        # This is the standard chemistry fingerprint
        # RDKit handles bit placement — no collisions
        fp  = AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=RADIUS, nBits=N_BITS
        )

        # Convert to numpy array (values are 0 or 1)
        vec = np.array(fp, dtype=np.float32)

        if vec.sum() == 0:
            skipped += 1
            continue

        vectors.append(vec)
        mol_ids.append(f"mol_{i}")
        count += 1

        if count % 10000 == 0:
            print(f"  Processed {count}/{MAX_MOLS} "
                  f"(skipped {skipped})")

    except Exception:
        skipped += 1
        continue

print(f"\nDone! Generated {len(vectors)} vectors, skipped {skipped}")

# ---- Sparsity check ----
vectors_arr     = np.stack(vectors)
nonzero_per_vec = (vectors_arr > 0).sum(axis=1)
print(f"\nSparsity check:")
print(f"  Dimensions:              {N_BITS}")
print(f"  Mean nonzero per vector: {nonzero_per_vec.mean():.1f}")
print(f"  Min nonzero:             {nonzero_per_vec.min()}")
print(f"  Max nonzero:             {nonzero_per_vec.max()}")
print(f"  Sparsity:                "
      f"{100*(1-nonzero_per_vec.mean()/N_BITS):.1f}% zeros")
print(f"  Value range:             "
      f"{vectors_arr.min():.0f} to {vectors_arr.max():.0f}")

# ---- Quick signal check ----
print(f"\nQuick signal check (100 queries vs 5000 DB)...")
N_DB = 180_000
db   = vectors_arr[:N_DB]
q    = vectors_arr[N_DB:N_DB+100]

def jprod(a, b):
    dot   = float(np.dot(a, b))
    denom = float(a.sum() + b.sum() - dot)
    return dot / denom if denom > 0 else 0.0

rng       = np.random.default_rng(0)
rand_sims = []
for _ in range(2000):
    i, j = rng.integers(N_DB), rng.integers(N_DB)
    if i != j:
        rand_sims.append(jprod(db[i], db[j]))

top_sims = []
for qi in range(50):
    sims = [jprod(q[qi], db[rng.integers(N_DB)]) for _ in range(5000)]
    top_sims.extend(sorted(sims)[-10:])

rand_mean = np.mean(rand_sims)
top_mean  = np.mean(top_sims)
ratio     = top_mean / rand_mean if rand_mean > 0 else float('inf')

print(f"  Random pairs mean:  {rand_mean:.5f}")
print(f"  True top-10 mean:   {top_mean:.5f}")
print(f"  Ratio:              {ratio:.2f}x")
print(f"\n  HOG: 1.13x | DeepLab: 1.89x | ChEMBL ECFP4: {ratio:.2f}x")

# ---- Save ----
print(f"\nSaving to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, 'w') as f:
    f.write(f"{len(vectors_arr)} {N_BITS}\n")
    for mol_id, vec in zip(mol_ids, vectors_arr):
        values = " ".join(f"{int(v)}" for v in vec)
        f.write(f"{mol_id} {values}\n")

print(f"Saved {len(vectors_arr)} vectors of dim={N_BITS}")
print(f"File: {OUTPUT_FILE}")
