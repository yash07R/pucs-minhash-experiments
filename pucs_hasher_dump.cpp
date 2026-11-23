/* =====================================================================
 * pucs_hasher.cpp — Product-Union Consistent Sampling (PUCS)
 * Complete C++ implementation matching Python pucs_hasher.py exactly
 *
 * Algorithm:
 *   Pre-compute T[h][r][k] = cumsum of exponential arrivals
 *   For each hash function h:
 *     For each dimension r where vec[r] > 0:
 *       Generate uniform U[r][k] ~ Uniform(0,1)
 *       Keep arrivals where U[r][k] <= vec[r]
 *       First kept arrival index = first_k[r]
 *       Arrival time = T[h][r][first_k[r]]
 *     Hash value = argmin(arrival_time) across all r
 *     Hash output = best_r * max_arrivals + best_k
 *
 * BUILD:
 *   g++ -O2 -std=c++17 -o pucs_hasher pucs_hasher.cpp -lm
 *
 * USAGE:
 *   ./pucs_hasher <vectors.bin> <num_hashes> <max_arrivals> <seed>
 *
 * Input: same binary format as cws_sequential
 *   int32 rows, int32 cols, float32 data[rows*cols]
 * =====================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <float.h>
#include <vector>

/* --------------------------------------------------------------------
 * MT19937 Mersenne Twister
 * ------------------------------------------------------------------ */
#define MT_N 624
#define MT_M 397
#define MATRIX_A   0x9908b0dfUL
#define UPPER_MASK 0x80000000UL
#define LOWER_MASK 0x7fffffffUL

typedef struct {
    uint32_t mt[MT_N];
    int mti;
} MT19937;

static void mt_init(MT19937 *s, uint32_t seed) {
    s->mt[0] = seed;
    for (s->mti = 1; s->mti < MT_N; s->mti++)
        s->mt[s->mti] = 1812433253UL *
            (s->mt[s->mti-1] ^ (s->mt[s->mti-1] >> 30)) + s->mti;
}

static uint32_t mt_next(MT19937 *s) {
    uint32_t y;
    static const uint32_t mag01[2] = {0x0UL, MATRIX_A};
    if (s->mti >= MT_N) {
        int kk;
        for (kk = 0; kk < MT_N-MT_M; kk++) {
            y = (s->mt[kk] & UPPER_MASK)|(s->mt[kk+1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk+MT_M] ^ (y>>1) ^ mag01[y&1];
        }
        for (; kk < MT_N-1; kk++) {
            y = (s->mt[kk] & UPPER_MASK)|(s->mt[kk+1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk+(MT_M-MT_N)] ^ (y>>1) ^ mag01[y&1];
        }
        y = (s->mt[MT_N-1] & UPPER_MASK)|(s->mt[0] & LOWER_MASK);
        s->mt[MT_N-1] = s->mt[MT_M-1] ^ (y>>1) ^ mag01[y&1];
        s->mti = 0;
    }
    y = s->mt[s->mti++];
    y ^= (y >> 11);
    y ^= (y << 7)  & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

/* Uniform in (0,1] */
static double mt_uniform01(MT19937 *s) {
    return ((double)mt_next(s) + 1.0) / 4294967297.0;
}

/* Exponential(1) = -log(uniform) */
static double mt_exponential(MT19937 *s) {
    return -log(mt_uniform01(s));
}

/* --------------------------------------------------------------------
 * PUCS Hasher class
 * ------------------------------------------------------------------ */
struct PUCSHasher {
    int num_coords;
    int num_hashes;
    int max_arrivals;
    uint32_t base_seed;

    /* T[h * num_coords * max_arrivals + r * max_arrivals + k]
     * Cumulative exponential arrivals — precomputed once */
    std::vector<float> T;

    PUCSHasher(int R, int H, int K, uint32_t seed)
        : num_coords(R), num_hashes(H), max_arrivals(K), base_seed(seed)
    {
        T.resize((size_t)H * R * K);
        MT19937 rng;
        mt_init(&rng, seed);

        /* Match Python: np.random.exponential(1.0, (H, R, K)) then cumsum */
        for (int h = 0; h < H; h++) {
            for (int r = 0; r < R; r++) {
                double cumsum = 0.0;
                for (int k = 0; k < K; k++) {
                    cumsum += mt_exponential(&rng);
                    T[(size_t)h*R*K + r*K + k] = (float)cumsum;
                }
            }
        }
    }

    /* Compute all H hash values for one vector X
     * Returns vector of H integers (hash values) */
    std::vector<int> compute_all_hashes(const float *X, uint32_t vec_seed) {
        int R = num_coords, H = num_hashes, K = max_arrivals;
        std::vector<int> results(H, -1);

        for (int h = 0; h < H; h++) {
            /* Unique seed per hash function — matches Python fix:
             * seed_val = abs(hash(vector_label) + global_h) % (2**31) */
            uint32_t seed_val = (vec_seed + (uint32_t)h) % 2147483648U;
            MT19937 rng;
            mt_init(&rng, seed_val);

            float best_time = FLT_MAX;
            int   best_r    = -1;
            int   best_k    = -1;

            for (int r = 0; r < R; r++) {
                if (X[r] <= 0.0f) continue;

                /* Generate U[r][0..K-1] ~ Uniform(0,1)
                 * Keep first k where U[r][k] <= X[r] */
                int first_k = -1;
                for (int k = 0; k < K; k++) {
                    double u = mt_uniform01(&rng);
                    if (u <= (double)X[r]) {
                        first_k = k;
                        break;
                    }
                }

                if (first_k < 0) continue; /* no arrival kept */

                float t = T[(size_t)h*R*K + r*K + first_k];
                if (t < best_time) {
                    best_time = t;
                    best_r    = r;
                    best_k    = first_k;
                }
            }

            if (best_r >= 0)
                results[h] = best_r * K + best_k;
        }
        return results;
    }
};

/* --------------------------------------------------------------------
 * Read binary vector file
 * ------------------------------------------------------------------ */
static float *read_bin(const char *path, int *rows, int *cols) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }
    int32_t r, c;
    fread(&r, 4, 1, f);
    fread(&c, 4, 1, f);
    *rows = r; *cols = c;
    float *data = (float*)malloc((size_t)r*c*sizeof(float));
    fread(data, sizeof(float), (size_t)r*c, f);
    fclose(f);
    return data;
}

/* --------------------------------------------------------------------
 * Main
 * ------------------------------------------------------------------ */
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
            "Usage: %s <vectors.bin> <num_hashes> <max_arrivals> <seed>\n",
            argv[0]);
        return 1;
    }

    const char *path    = argv[1];
    int   num_hashes    = atoi(argv[2]);
    int   max_arrivals  = atoi(argv[3]);
    uint32_t seed       = (uint32_t)strtoul(argv[4], NULL, 10);

    int rows, cols;
    float *vecs = read_bin(path, &rows, &cols);

    fprintf(stderr, "Loaded %d x %d from %s\n", rows, cols, path);
    fprintf(stderr, "PUCS: H=%d K=%d seed=%u\n",
            num_hashes, max_arrivals, seed);

    FILE *out = (argc > 5) ? fopen(argv[5], "wb") : NULL;
    PUCSHasher hasher(cols, num_hashes, max_arrivals, seed);

    for (int i = 0; i < rows; i++) {
        const float *X = vecs + (size_t)i * cols;
        /* vec_seed = 0 for all vectors (no object_id dependency)
         * matches Python when vector_label gives same hash contribution */
        auto hashes = hasher.compute_all_hashes(X, 0);
        (void)hashes; if (out) fwrite(hashes.data(), sizeof(hashes[0]), hashes.size(), out); /* suppress output for timing */
    }

    if (out) fclose(out);
    fprintf(stderr, "Done.\n");
    free(vecs);
    return 0;
}
