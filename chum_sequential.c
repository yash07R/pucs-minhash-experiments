/* =====================================================================
 * chum_sequential.c — Chum MinHash sequential
 * Matches actual Chum MPI implementation (geoutil.cpp)
 * Source: Chum et al., BMVC 2008
 *
 * Hash formula: h(vec) = argmin_i(-log(u_i) / vec[i])
 * where u_i ~ Uniform(0,1)
 *
 * BUILD:
 *   gcc -O2 -o chum_sequential chum_sequential.c -lm
 *
 * USAGE:
 *   ./chum_sequential <vectors.bin> <num_tables> <seed>
 * =====================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <float.h>

/* ── MT19937 ──────────────────────────────────────────────────────── */
#define MT_N 624
#define MT_M 397
#define MATRIX_A   0x9908b0dfUL
#define UPPER_MASK 0x80000000UL
#define LOWER_MASK 0x7fffffffUL

typedef struct { uint32_t mt[MT_N]; int mti; } MT19937;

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

static double mt_uniform01(MT19937 *s) {
    double u = ((double)mt_next(s) + 1.0) / 4294967297.0;
    return u;
}

/* ── Chum hash parameters ─────────────────────────────────────────── */
/* uniSample[k][i] = -log(uniform) precomputed per table per dim */
typedef struct {
    int num_tables;
    int num_dims;
    double *samples; /* [num_tables * num_dims] = -log(uniform) */
} ChumParams;

static ChumParams chum_params_alloc(int K, int D, uint32_t seed) {
    ChumParams p;
    p.num_tables = K;
    p.num_dims   = D;
    p.samples = (double*)malloc((size_t)K * D * sizeof(double));

    MT19937 rng;
    mt_init(&rng, seed);

    for (int k = 0; k < K; k++) {
        for (int i = 0; i < D; i++) {
            double u = mt_uniform01(&rng);
            p.samples[(size_t)k * D + i] = -log(u);
        }
    }
    return p;
}

/* ── Chum hash: argmin(-log(u_i) / vec[i]) ───────────────────────── */
static int chum_hash(const ChumParams *p, const float *w, int table_idx) {
    int D = p->num_dims;
    size_t base = (size_t)table_idx * D;

    double best = DBL_MAX;
    int    best_i = -1;

    for (int i = 0; i < D; i++) {
        if (w[i] <= 0.0f) continue;
        double h = p->samples[base + i] / (double)w[i];
        if (h < best) {
            best   = h;
            best_i = i;
        }
    }
    return best_i;
}

/* ── Read binary vector file ──────────────────────────────────────── */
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

/* ── Main ─────────────────────────────────────────────────────────── */
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: %s <vectors.bin> <num_tables> <seed>\n", argv[0]);
        return 1;
    }

    const char *path  = argv[1];
    int  num_tables   = atoi(argv[2]);
    uint32_t seed     = (uint32_t)strtoul(argv[3], NULL, 10);

    int rows, cols;
    float *vecs = read_bin(path, &rows, &cols);

    fprintf(stderr, "Loaded %d x %d from %s\n", rows, cols, path);
    fprintf(stderr, "Chum: K=%d seed=%u\n", num_tables, seed);

    int sum = 0;
    ChumParams params = chum_params_alloc(num_tables, cols, seed);

    for (int i = 0; i < rows; i++) {
        const float *w = vecs + (size_t)i * cols;
        for (int k = 0; k < num_tables; k++) {
            int h = chum_hash(&params, w, k);
            sum += h;
        }
    }

    fprintf(stderr, "sum=%d\n", sum);
    fprintf(stderr, "Done.\n");
    free(params.samples);
    free(vecs);
    return 0;
}
