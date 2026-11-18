"""PUCS (Product-Union Consistent Sampling) -- sorted, early-stopping version.

Same as pucs_baseline.py except compute_hash / compute_all_hashes:
  * coordinates are visited in decreasing order of X[r] (sorted once per vector);
  * arrival times in a coordinate increase, so scanning coordinate r stops as soon
    as T[r][k] >= earliest_time -- no later arrival of r can be earlier.
It returns exactly the same hash as the baseline, with far fewer checks.

Usage:
  python pucs_sorted.py
"""
import time

import numpy as np

CONFIG = dict(
    n_dimension=1144,     # vector dimension |R|
    n_hashes=400,       # number of hash functions
    n_experiments=300,  # number of random vector pairs
    max_arrivals=100,   # Poisson arrivals pre-generated per coordinate
    seed_hasher=42,
    seed_vectors=456,
)


class PUCSHasher:
    """Product-Union Consistent Sampling (PUCS) hash function."""

    def __init__(self, num_coordinates, num_hash_functions, max_arrivals=100, seed=42):
        np.random.seed(seed)
        self.R = num_coordinates
        self.num_hash_functions = num_hash_functions
        self.max_arrivals = max_arrivals
        self.n_checks = 0

        # T[h][r][k] = k-th arrival time of a rate-1 Poisson process for hash h,
        # coordinate r. Shared by every vector.
        self.T = []
        for h in range(num_hash_functions):
            hash_arrivals = []
            for r in range(self.R):
                inter_arrivals = np.random.exponential(1.0, max_arrivals)
                arrivals = np.cumsum(inter_arrivals)
                hash_arrivals.append(arrivals)
            self.T.append(hash_arrivals)

        # U[h][label][r][k] = uniform for hash h, vector label, coordinate r,
        # arrival k. Private to each vector label; generated on first use.
        self.U = {h: {} for h in range(num_hash_functions)}

    def _get_uniform_variables(self, hash_idx, vector_label):
        if vector_label not in self.U[hash_idx]:
            seed_val = abs(hash(vector_label) + hash_idx) % (2**31)
            np.random.seed(seed_val)
            self.U[hash_idx][vector_label] = [
                np.random.uniform(0, 1, self.max_arrivals) for _ in range(self.R)
            ]
        return self.U[hash_idx][vector_label]

    def compute_hash(self, X, vector_label, hash_idx=0, order=None):
        """(r, k) of the earliest kept arrival: arrival k at coordinate r is kept
        if U[h][label][r][k] <= X[r]. Returns None if nothing is kept."""
        X = np.asarray(X)
        assert len(X) == self.R
        if order is None:
            order = self._order(X)
        U_vars = self._get_uniform_variables(hash_idx, vector_label)

        earliest_time = np.inf
        earliest_pair = None
        for r in order:  # positive coordinates, largest value first
            for k in range(self.max_arrivals):
                if self.T[hash_idx][r][k] >= earliest_time:
                    break  # arrival times increase: no later arrival of r can win
                self.n_checks += 1
                if U_vars[r][k] <= X[r]:
                    earliest_time = self.T[hash_idx][r][k]
                    earliest_pair = (int(r), k)
                    break
        return earliest_pair

    @staticmethod
    def _order(X):
        """Positive coordinates sorted by value, largest first."""
        pos = np.flatnonzero(X > 0)
        return pos[np.argsort(-X[pos], kind="stable")]

    def compute_all_hashes(self, X, vector_label):
        X = np.asarray(X)
        order = self._order(X)  # sort once per vector, reuse for every hash
        return [self.compute_hash(X, vector_label, h, order) for h in range(self.num_hash_functions)]

    def forget(self, vector_label):
        """Drop the cached uniforms of a label that will not be hashed again."""
        for h in range(self.num_hash_functions):
            self.U[h].pop(vector_label, None)


def jaccard_product_similarity(A, B):
    """J_prod(A, B) = sum(A*B) / sum(A + B - A*B)."""
    A, B = np.asarray(A), np.asarray(B)
    den = np.sum(A + B - A * B)
    return np.sum(A * B) / den if den > 0 else 0.0


def estimate_similarity_from_hashes(hashes_A, hashes_B):
    return sum(1 for a, b in zip(hashes_A, hashes_B) if a == b) / len(hashes_A)


def run_experiment(cfg=CONFIG, hasher_cls=PUCSHasher, verbose=True):
    hasher = hasher_cls(cfg["n_dimension"], cfg["n_hashes"], cfg["max_arrivals"], cfg["seed_hasher"])
    cemetery_vecs = []
    with open('/media/8TB-4/asbmr/norm_quad_vectors/cemetery_data_vectors.csv') as f:
        nr, nd = map(int, f.readline().split())
        for _ in range(cfg["n_experiments"] * 2 + 100):
            p = f.readline().split()
            cemetery_vecs.append(np.array(p[1:], dtype=np.float64))
    np.random.seed(cfg["seed_vectors"])
    idx = np.random.choice(len(cemetery_vecs), size=(cfg["n_experiments"], 2), replace=False)
    pairs = [(cemetery_vecs[i], cemetery_vecs[j]) for i,j in idx]

    true_s, est_s, all_hashes = [], [], []
    t0 = time.time()
    for i, (A, B) in enumerate(pairs):
        hA = hasher.compute_all_hashes(A, f"A_{i}")
        hB = hasher.compute_all_hashes(B, f"B_{i}")
        hasher.forget(f"A_{i}"); hasher.forget(f"B_{i}")
        true_s.append(jaccard_product_similarity(A, B))
        est_s.append(estimate_similarity_from_hashes(hA, hB))
        all_hashes.append((hA, hB))
    secs = time.time() - t0

    true_s, est_s = np.array(true_s), np.array(est_s)
    err = est_s - true_s
    n_hash_calls = 2 * cfg["n_experiments"] * cfg["n_hashes"]
    if verbose:
        print(f"{hasher_cls.__name__}: {cfg['n_experiments']} pairs, d={cfg['n_dimension']}, "
              f"{cfg['n_hashes']} hashes")
        print(f"  true J: mean {true_s.mean():.4f}  sd {true_s.std():.4f}  "
              f"range [{true_s.min():.4f}, {true_s.max():.4f}]")
        print(f"  estimated J: mean {est_s.mean():.4f}  sd {est_s.std():.4f}")
        print(f"  bias {err.mean():+.4f}  MAE {np.abs(err).mean():.4f}  RMSE {np.sqrt((err**2).mean()):.4f}  "
              f"95th pct |error| {np.percentile(np.abs(err), 95):.4f}  "
              f"corr {np.corrcoef(true_s, est_s)[0, 1]:.4f}")
        print(f"  arrivals checked / hash {hasher.n_checks / n_hash_calls:.2f}")
        print(f"  hashing time            {secs:.1f} s")
    return dict(true=true_s, est=est_s, hashes=all_hashes, checks=hasher.n_checks, secs=secs)


if __name__ == "__main__":
    run_experiment()
