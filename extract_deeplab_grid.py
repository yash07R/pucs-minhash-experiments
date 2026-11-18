"""
extract_deeplab_grid.py

Extracts DeepLab vectors using spatial grid pooling instead of
global average pooling. Tests multiple grid sizes and runs the
Jprod signal check on each to find the best one.

Grid sizes tested:
  4x4  -> 16 regions x 21 classes = 336 dimensions
  8x8  -> 64 regions x 21 classes = 1344 dimensions

For each grid size:
  1. Extract vectors for all images
  2. Run Jprod signal check (random pairs vs true top-10)
  3. Print ratio so we can compare
"""

import os
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import numpy as np

# ---- Config ----
IMAGE_DIR  = os.path.expanduser("~/Jprod/data/VOCdevkit/VOC2012/JPEGImages")
BATCH_SIZE = 32
GRID_SIZES = [16]   # test 4x4 and 8x8

# Signal check config
N_DATABASE = 15_000
N_QUERIES  = 500
K          = 10

# ---- Setup ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading DeepLab v3 model...")
model = models.segmentation.deeplabv3_resnet101(weights="DEFAULT")
model.eval()
model.to(device)
print("Model loaded.\n")

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

image_files = sorted([
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
])
print(f"Found {len(image_files)} images\n")


# ---- Signal check function ----
def jprod_matrix(query, database):
    dot    = database @ query
    sum_db = database.sum(axis=1)
    sum_q  = query.sum()
    denom  = sum_db + sum_q - dot
    denom  = np.where(denom > 0, denom, 1.0)
    return dot / denom

def signal_check(vectors, grid_size):
    db  = vectors[:N_DATABASE]
    q   = vectors[N_DATABASE: N_DATABASE + N_QUERIES]

    # True top-k similarities
    top_k_sims = []
    for qi in range(len(q)):
        sims = jprod_matrix(q[qi], db)
        top_k_idx = np.argpartition(-sims, K)[:K]
        top_k_sims.append(sims[top_k_idx])
    top_k_sims = np.concatenate(top_k_sims)

    # Random pair similarities
    rng   = np.random.default_rng(0)
    idx_a = rng.integers(0, N_DATABASE, 3000)
    idx_b = rng.integers(0, N_DATABASE, 3000)
    rand_sims = []
    for a, b in zip(idx_a, idx_b):
        if a == b:
            continue
        s = jprod_matrix(db[a], db[b:b+1])
        rand_sims.append(float(s[0]))
    rand_sims = np.array(rand_sims)

    ratio = top_k_sims.mean() / rand_sims.mean() if rand_sims.mean() > 0 else float('inf')
    gap   = top_k_sims.mean() - rand_sims.mean()

    print(f"\n  Grid {grid_size}x{grid_size} ({grid_size*grid_size*21} dims) signal check:")
    print(f"    Random pairs mean:    {rand_sims.mean():.5f}")
    print(f"    True top-{K} mean:     {top_k_sims.mean():.5f}")
    print(f"    Gap:                  {gap:.5f}")
    print(f"    Ratio:                {ratio:.2f}x")

    return ratio


# ---- Extract and test each grid size ----
best_grid  = None
best_ratio = 0
results    = {}

for grid_size in GRID_SIZES:
    dims = grid_size * grid_size * 21
    print(f"{'='*60}")
    print(f"Extracting {grid_size}x{grid_size} grid vectors ({dims} dims)...")

    all_vectors = []
    all_ids     = []

    with torch.no_grad():
        for batch_start in tqdm(range(0, len(image_files), BATCH_SIZE)):
            batch_files = image_files[batch_start: batch_start + BATCH_SIZE]
            batch_imgs  = []
            batch_ids   = []

            for fname in batch_files:
                try:
                    img = Image.open(os.path.join(IMAGE_DIR, fname)).convert("RGB")
                    batch_imgs.append(transform(img))
                    batch_ids.append(os.path.splitext(fname)[0])
                except Exception as e:
                    continue

            if not batch_imgs:
                continue

            batch_tensor = torch.stack(batch_imgs).to(device)
            output = model(batch_tensor)["out"]  # (B, 21, 256, 256)

            B, C, H, W = output.shape
            cell_h = H // grid_size
            cell_w = W // grid_size

            # Pool each grid region separately
            region_vecs = []
            for i in range(grid_size):
                for j in range(grid_size):
                    region = output[
                        :, :,
                        i*cell_h:(i+1)*cell_h,
                        j*cell_w:(j+1)*cell_w
                    ]  # (B, 21, cell_h, cell_w)
                    pooled = region.mean(dim=[2, 3])  # (B, 21)
                    probs  = torch.softmax(pooled, dim=1)
                    region_vecs.append(probs)

            # Concatenate all regions: (B, grid*grid*21)
            vec = torch.cat(region_vecs, dim=1)
            all_vectors.extend(vec.cpu().numpy().astype(np.float32))
            all_ids.extend(batch_ids)

    vectors = np.stack(all_vectors)
    print(f"  Extracted {len(vectors)} vectors of dim={vectors.shape[1]}")

    # Save to file
    out_file = os.path.expanduser(f"~/Jprod/deeplab_vectors_{grid_size}x{grid_size}.txt")
    print(f"  Saving to {out_file}...")
    with open(out_file, 'w') as f:
        f.write(f"{len(vectors)} {vectors.shape[1]}\n")
        for img_id, vec in zip(all_ids, vectors):
            values = " ".join(f"{v:.10f}" for v in vec)
            f.write(f"{img_id} {values}\n")

    # Run signal check
    ratio = signal_check(vectors, grid_size)
    results[grid_size] = ratio

    if ratio > best_ratio:
        best_ratio = ratio
        best_grid  = grid_size


# ---- Summary ----
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"  1x1: 1.42x  4x4: 1.85x  8x8: 1.89x")
for g, r in results.items():
    print(f"  {g}x{g} ({g*g*21} dims):  {r:.2f}x")
print(f"\n  Best grid: {best_grid}x{best_grid} with ratio {best_ratio:.2f}x")
print(f"  Use deeplab_vectors_{best_grid}x{best_grid}.txt for the recall experiment.")
