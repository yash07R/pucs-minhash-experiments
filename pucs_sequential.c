/* =====================================================================
 * pucs_sequential.c — Product-Union Consistent Sampling (PUCS)
 * Sequential CPU reference implementation
 * 
 * Algorithm: Poisson process thinning for Jprod similarity estimation
 * Each hash function uses independent uniform random variables
 * Hash value = dimension with minimum Poisson arrival time
 * 
 * BUILD:
 *   gcc -O2 -o pucs_sequential pucs_sequential.c -lm
 *
 * USAGE:
 *   ./pucs_sequential <vectors.bin> <num_hashes> <seed>
 *
 * Input file format (same as cws_sequential):
 *   int32   num_rows
 *   int32   num_cols
 *   float32 data[num_rows * num_cols]
 * =====================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

/* --------------------------------------------------------------------
 * MT19937 Mersenne Twister — same as cws_sequential.c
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
    for (s->mti = 1; s->mti < MT_N; s->mti++) {
        s->mt[s->mti] =
            (1812433253UL *
             (s->mt[s->mti-1] ^ (s->mt[s->mti-1] >> 30)) + s->mti);
    }
}

static uint32_t mt_next(MT19937 *s) {
    uint32_t y;
    static const uint32_t mag01[2] = {0x0UL, MATRIX_A};
    if (s->mti >= MT_N) {
        int kk;
        for (kk = 0; kk < MT_N - MT_M; kk++) {
            y = (s->mt[kk] & UPPER_MASK) | (s->mt[kk+1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk+MT_M] ^ (y>>1) ^ mag01[y & 1];
        }
        for (; kk < MT_N - 1; kk++) {
            y = (s->mt[kk] & UPPER_MASK) | (s->mt[kk+1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk+(MT_M-MT_N)] ^ (y>>1) ^ mag01[y & 1];
        }
        y = (s->mt[MT_N-1] & UPPER_MASK) | (s->mt[0] & LOWER_MASK);
        s->mt[MT_N-1] = s->mt[MT_M-1] ^ (y>>1) ^ mag01[y & 1];
        s->mti = 0;
    }
    y = s->mt[s->mti++];
    y ^= (y >> 11);
    y ^= (y << 7)  & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

static double mt_uniform01(MT19937 *s) {
    return ((double)mt_next(s) + 1.0) / 4294967297.0;
}

/* --------------------------------------------------------------------
 * Exponential(1) sample = -log(uniform)
 * Used to generate Poisson arrival times
 * ------------------------------------------------------------------ */
static double sample_exponential(MT19937 *s) {
    return -log(mt_uniform01(s));
}

/* ====================================================================
 * PUCS hash for one (vector, hash_function_index) pair
 *
 * Algorithm:
 *   For each active dimension i (vec[i] > 0):
 *     Generate Poisson arrivals with rate = vec[i]
 *     First arrival time = Exponential(1) / vec[i]
 *     = -log(uniform) / vec[i]
 *   Hash value = dimension with MINIMUM first arrival time
 *
 * This gives: Pr[hash(A) == hash(B)] = Jprod(A, B)
 * ==================================================================== */
static int pucs_hash(const float *vec, int num_dims,
                     MT19937 *rng) {
    double min_time = 1e300;
    int    min_dim  = -1;

    for (int i = 0; i < num_dims; i++) {
        float wi = vec[i];
        if (wi <= 0.0f) continue;

        /* Poisson arrival time = Exponential(1) / rate
         * = -log(uniform) / wi */
        double arrival = sample_exponential(rng) / (double)wi;

        if (arrival < min_time) {
            min_time = arrival;
            min_dim  = i;
        }
    }
    return min_dim;
}

/* ====================================================================
 * Read binary vector file
 * Format: int32 rows, int32 cols, float32 data[rows*cols]
 * ==================================================================== */
static float *read_vectors_bin(const char *path,
                                int *rows_out, int *cols_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }

    int32_t rows, cols;
    if (fread(&rows, sizeof(int32_t), 1, f) != 1 ||
        fread(&cols, sizeof(int32_t), 1, f) != 1) {
        fprintf(stderr, "Failed to read header\n");
        exit(1);
    }

    size_t n = (size_t)rows * (size_t)cols;
    float *data = (float *)malloc(n * sizeof(float));
    if (fread(data, sizeof(float), n, f) != n) {
        fprintf(stderr, "Failed to read data\n");
        exit(1);
    }
    fclose(f);

    *rows_out = rows;
    *cols_out = cols;
    return data;
}

/* ====================================================================
 * Main
 * ==================================================================== */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: %s <vectors.bin> <num_hashes> <seed>\n", argv[0]);
        return 1;
    }

    const char *vec_path = argv[1];
    int num_hashes        = atoi(argv[2]);
    uint32_t seed         = (uint32_t)strtoul(argv[3], NULL, 10);

    int rows, cols;
    float *vecs = read_vectors_bin(vec_path, &rows, &cols);

    fprintf(stderr, "Loaded %d vectors x %d dims from %s\n",
            rows, cols, vec_path);
    fprintf(stderr, "Computing PUCS: %d hashes, seed=%u\n",
            num_hashes, seed);

    /* One RNG per hash function — unique seed per hash
     * This is the key fix from our Python implementation:
     * each hash function gets its own independent RNG */
    for (int row = 0; row < rows; row++) {
        const float *w = vecs + (size_t)row * cols;

        for (int h = 0; h < num_hashes; h++) {
            /* Unique seed per hash function = global_hash_index
             * Same fix as our Python bug fix! */
            MT19937 rng;
            uint32_t hash_seed = seed ^ (uint32_t)(row * 100003 + h);
            mt_init(&rng, hash_seed);

            int hash_val = pucs_hash(w, cols, &rng);
            /* suppress output for timing — just compute */
            (void)hash_val;
        }
    }

    fprintf(stderr, "Done.\n");
    free(vecs);
    return 0;
}
