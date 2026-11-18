/* =====================================================================
 * cws_sequential.c  —  Consistent Weighted Sampling (CWS)
 *                       plain sequential CPU reference implementation
 *
 * No parallelism, no hardware-specific code — this is the "ground
 * truth" math for CWS-based MinHash-style signatures, useful as a
 * correctness oracle for any accelerated (FPGA/GPU/SIMD) version.
 *
 * ---------------------------------------------------------------------
 * ALGORITHM  (Manasse/McSherry/Talwar 2010; improved by Ioffe 2010)
 * ---------------------------------------------------------------------
 * Goal: given a nonnegative weighted vector w[0..D-1], produce K
 * "samples" (one per hash table) such that two vectors with similar
 * weights are very likely to produce the same sample in each table.
 * Used exactly like a MinHash signature for LSH banding.
 *
 * Per-table random parameters, one triple per input dimension i:
 *     r[k][i]    ~ Gamma(shape=2, scale=1)
 *     c[k][i]    ~ Gamma(shape=2, scale=1)
 *     beta[k][i] ~ Uniform(0, 1)
 *
 * For an input vector w[], the CWS sample for table k is:
 *
 *   for every active dimension i (w[i] > 0):
 *       t_i = floor( log(w[i]) / r[k][i] + beta[k][i] )
 *       y_i = exp( r[k][i] * (t_i - beta[k][i]) )
 *       a_i = c[k][i] / y_i
 *
 *   sample_k = argmin_i a_i      -> the pair (i*, t_i*)
 *
 * (i*, t_i*) is the CWS hash for that table. It is consistent: two
 * similar weighted sets land on the same (i*, t_i*) with probability
 * related to their weighted Jaccard similarity, which is why this
 * can feed the same LSH banding step a MinHash signature would.
 *
 * Gamma(2,1) sampling: a Gamma(2,1) variate is the sum of two
 * independent Exponential(1) variates, and Exponential(1) is
 * -log(uniform(0,1)). So:
 *     gamma2(u1, u2) = -log(u1) - log(u2) = -log(u1 * u2)
 *
 * ---------------------------------------------------------------------
 * BUILD
 * ---------------------------------------------------------------------
 *     gcc -O2 -o cws_sequential cws_sequential.c -lm
 *
 * ---------------------------------------------------------------------
 * USAGE
 * ---------------------------------------------------------------------
 *     ./cws_sequential <vectors.bin> <num_tables> <seed>
 *
 * Input file format:
 *     int32   num_rows
 *     int32   num_cols
 *     float32 data[num_rows * num_cols]     (row-major, nonnegative)
 *
 * Output (stdout), one line per (row, table):
 *     row=<r> table=<k> i*=<dim> t=<int> hash=<uint32 folded value>
 *
 * The folded 32-bit hash is just a convenience for downstream code
 * that wants a single integer per (row, table) instead of the raw
 * (i*, t_i*) pair; it is NOT part of the CWS definition itself.
 * =====================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

/* --------------------------------------------------------------------
 * MT19937 (Mersenne Twister) — self-contained, deterministic, so the
 * same seed always reproduces the same r/c/beta tables and therefore
 * the same signatures. Standard reference implementation.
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
            (1812433253UL * (s->mt[s->mti - 1] ^ (s->mt[s->mti - 1] >> 30)) + s->mti);
    }
}

static uint32_t mt_next(MT19937 *s) {
    uint32_t y;
    static const uint32_t mag01[2] = {0x0UL, MATRIX_A};

    if (s->mti >= MT_N) {
        int kk;
        for (kk = 0; kk < MT_N - MT_M; kk++) {
            y = (s->mt[kk] & UPPER_MASK) | (s->mt[kk + 1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk + MT_M] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        for (; kk < MT_N - 1; kk++) {
            y = (s->mt[kk] & UPPER_MASK) | (s->mt[kk + 1] & LOWER_MASK);
            s->mt[kk] = s->mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        y = (s->mt[MT_N - 1] & UPPER_MASK) | (s->mt[0] & LOWER_MASK);
        s->mt[MT_N - 1] = s->mt[MT_M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
        s->mti = 0;
    }

    y = s->mt[s->mti++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);
    return y;
}

/* Uniform double in the open interval (0,1), never exactly 0 or 1 so
 * log() and division below are always well-defined. */
static double mt_uniform01(MT19937 *s) {
    double u = ((double)mt_next(s) + 1.0) / 4294967297.0; /* (2^32)+1 */
    return u;
}

/* --------------------------------------------------------------------
 * Gamma(shape=2, scale=1) sampler via sum of two Exponential(1)s.
 * ------------------------------------------------------------------ */
static double sample_gamma2(MT19937 *s) {
    double u1 = mt_uniform01(s);
    double u2 = mt_uniform01(s);
    return -log(u1) - log(u2);
}

/* ====================================================================
 * CWS parameter tables: one r[k][i], c[k][i], beta[k][i] per
 * (table, dimension) pair.
 * ==================================================================== */
typedef struct {
    int num_tables;   /* K */
    int num_dims;     /* D */
    double *r;        /* [K*D] */
    double *c;        /* [K*D] */
    double *beta;      /* [K*D] */
} CwsParams;

static CwsParams cws_params_alloc(int num_tables, int num_dims, uint32_t seed) {
    CwsParams p;
    p.num_tables = num_tables;
    p.num_dims   = num_dims;
    p.r    = (double *)malloc((size_t)num_tables * num_dims * sizeof(double));
    p.c    = (double *)malloc((size_t)num_tables * num_dims * sizeof(double));
    p.beta = (double *)malloc((size_t)num_tables * num_dims * sizeof(double));

    MT19937 rng;
    mt_init(&rng, seed);

    for (int k = 0; k < num_tables; k++) {
        for (int i = 0; i < num_dims; i++) {
            size_t idx = (size_t)k * num_dims + i;
            p.r[idx]    = sample_gamma2(&rng);
            p.c[idx]    = sample_gamma2(&rng);
            p.beta[idx] = mt_uniform01(&rng);
        }
    }
    return p;
}

static void cws_params_free(CwsParams *p) {
    free(p->r);
    free(p->c);
    free(p->beta);
}

/* ====================================================================
 * Core CWS hash for one (vector, table) pair.
 * w[]        : input weight vector, length num_dims, entries >= 0
 * table_idx  : which hash table (0..K-1)
 * out_dim    : receives i* (argmin dimension)
 * out_t      : receives t_i* (the integer level at i*)
 * ==================================================================== */
static void cws_hash(const CwsParams *p, const float *w, int table_idx,
                      int *out_dim, int *out_t) {
    int num_dims = p->num_dims;
    size_t base = (size_t)table_idx * num_dims;

    double best_a = 0.0;
    int    best_i = -1;
    int    best_t = 0;
    int    first  = 1;

    for (int i = 0; i < num_dims; i++) {
        float wi = w[i];
        if (wi <= 0.0f) continue; /* only active (nonzero) dimensions */

        double r_i    = p->r[base + i];
        double c_i    = p->c[base + i];
        double beta_i = p->beta[base + i];

        double t_real = log((double)wi) / r_i + beta_i;
        double t_i    = floor(t_real);
        double y_i    = exp(r_i * (t_i - beta_i));
        double a_i    = c_i / (y_i * exp(r_i));

        if (first || a_i < best_a) {
            best_a = a_i;
            best_i = i;
            best_t = (int)t_i;
            first  = 0;
        }
    }

    *out_dim = best_i;
    *out_t   = best_t;
}

/* Fold (dim, t) into a single 32-bit hash for convenience downstream
 * (e.g. feeding the same banding step used for MinHash signatures).
 * Plain, non-cryptographic mix — swap for whatever your pipeline
 * already uses if you need it to match exactly. */
static uint32_t fold_sample(int dim, int t) {
    uint32_t h = 2166136261u; /* FNV-1a offset basis */
    h ^= (uint32_t)dim; h *= 16777619u;
    h ^= (uint32_t)t;   h *= 16777619u;
    return h;
}

/* ====================================================================
 * Minimal .bin reader matching the project's existing vector format:
 *   int32 rows, int32 cols, float32 data[rows*cols]
 * ==================================================================== */
static float *read_vectors_bin(const char *path, int *rows_out, int *cols_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }

    int32_t rows, cols;
    if (fread(&rows, sizeof(int32_t), 1, f) != 1 ||
        fread(&cols, sizeof(int32_t), 1, f) != 1) {
        fprintf(stderr, "Failed to read header from %s\n", path);
        exit(1);
    }

    size_t n = (size_t)rows * (size_t)cols;
    float *data = (float *)malloc(n * sizeof(float));
    if (fread(data, sizeof(float), n, f) != n) {
        fprintf(stderr, "Failed to read %zu floats from %s\n", n, path);
        exit(1);
    }
    fclose(f);

    *rows_out = rows;
    *cols_out = cols;
    return data;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <vectors.bin> <num_tables> <seed>\n", argv[0]);
        return 1;
    }

    const char *vec_path = argv[1];
    int num_tables        = atoi(argv[2]);
    uint32_t seed          = (uint32_t)strtoul(argv[3], NULL, 10);

    int rows, cols;
    float *vecs = read_vectors_bin(vec_path, &rows, &cols);

    fprintf(stderr, "Loaded %d vectors x %d dims from %s\n", rows, cols, vec_path);
    fprintf(stderr, "Building CWS parameters: %d tables x %d dims, seed=%u\n",
            num_tables, cols, seed);

    CwsParams params = cws_params_alloc(num_tables, cols, seed);

    for (int row = 0; row < rows; row++) {
        const float *w = vecs + (size_t)row * cols;
        for (int k = 0; k < num_tables; k++) {
            int dim, t;
            cws_hash(&params, w, k, &dim, &t);
            uint32_t h = fold_sample(dim, t);
            printf("row=%d table=%d i*=%d t=%d hash=%u\n", row, k, dim, t, h);
        }
    }

    cws_params_free(&params);
    free(vecs);
    return 0;
}
