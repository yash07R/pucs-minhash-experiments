import numpy as np

class PUCSHasher:
    """
    PUCS Hasher — vectorized, chunked, integer output.
    Fixed version: each hash function gets unique uniform variables.
    """
    def __init__(self, num_coordinates, num_hash_functions,
                 max_arrivals=100, seed=42, hash_chunk_size=16):
        np.random.seed(seed)
        self.R               = num_coordinates
        self.num_hash_functions = num_hash_functions
        self.max_arrivals    = max_arrivals
        self.hash_chunk_size = hash_chunk_size
        inter    = np.random.exponential(
            1.0, (num_hash_functions, num_coordinates, max_arrivals)
        )
        self.T   = np.cumsum(inter, axis=2).astype(np.float32)

    def _get_uniforms_chunk(self, vector_label, h_start, h_end):
        n_h = h_end - h_start
        U   = np.zeros((n_h, self.R, self.max_arrivals), dtype=np.float32)
        for i in range(n_h):
            global_h = h_start + i
            # Fix: unique seed per individual hash function
            seed_val = abs(hash(vector_label) + global_h) % (2**31)
            rng      = np.random.default_rng(seed_val)
            U[i]     = rng.uniform(0, 1, (self.R, self.max_arrivals))
        return U

    def compute_all_hashes(self, X, vector_label):
        X        = np.asarray(X, dtype=np.float32)
        positive = X > 0
        results  = [-1] * self.num_hash_functions

        for h_start in range(0, self.num_hash_functions, self.hash_chunk_size):
            h_end = min(h_start + self.hash_chunk_size, self.num_hash_functions)
            n_h   = h_end - h_start

            U    = self._get_uniforms_chunk(vector_label, h_start, h_end)
            kept = (U <= X[None, :, None]) & positive[None, :, None]

            has_any = kept.any(axis=2)
            first_k = np.argmax(kept, axis=2)

            T_chunk       = self.T[h_start:h_end]
            h_idx         = np.arange(n_h)[:, None]
            r_idx         = np.arange(self.R)[None, :]
            arrival_times = T_chunk[h_idx, r_idx, first_k]
            arrival_times = np.where(has_any, arrival_times, np.inf)

            best_r     = np.argmin(arrival_times, axis=1)
            best_k     = first_k[h_idx.ravel(), best_r]
            best_times = arrival_times[h_idx.ravel(), best_r]

            for i in range(n_h):
                global_h = h_start + i
                if best_times[i] == np.inf:
                    results[global_h] = -1
                else:
                    results[global_h] = int(best_r[i]) * self.max_arrivals + int(best_k[i])

        return results

    def compute_hash(self, X, vector_label, hash_idx=0):
        return self.compute_all_hashes(X, vector_label)[hash_idx]
