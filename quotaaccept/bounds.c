/* Intervals for the fallback probability x and the thresholds D_j from bucketed laws.
 *
 * Bucket s has masses P[s], Q[s] and all its ratios p/q lie in [lo[s], hi[s]]. Merging a bucket into one token gives a
 * lower pair (phi^- <= phi); splitting it into two tokens at ratios lo[s] and hi[s] gives an upper pair (phi <= phi^+).
 * QuotaAccept on the two pairs brackets x and every D_j.
 *
 * out = [x^-, x^+, D^-_1, ..., D^-_{b+1}, D^+_1, ..., D^+_{b+1}].
 * bounds.py contains the same computation in Python; the two agree bitwise. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TOLERANCE 1e-16
#define MAX_STEPS 200

typedef struct { double r, p, q; } token;

typedef struct {
    int m;
    double *r;          /* [m]     sorted ratios */
    double *pc, *qc;    /* [m + 1] prefix sums of p and q */
    double *phi;        /* [m]     phi at each ratio */
} curve;

static void merge_sort(token *a, token *tmp, int m)
{
    token *src = a, *dst = tmp, *t;
    int w, i;
    for (w = 1; w < m; w *= 2) {
        for (i = 0; i < m; i += 2 * w) {
            int mid = i + w < m ? i + w : m, hi = i + 2 * w < m ? i + 2 * w : m;
            int x = i, y = mid, k = i;
            while (x < mid && y < hi) dst[k++] = src[y].r < src[x].r ? src[y++] : src[x++];
            while (x < mid) dst[k++] = src[x++];
            while (y < hi) dst[k++] = src[y++];
        }
        t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, (size_t)m * sizeof(token));
}

/* storage: 4 n + 2 doubles */
static void build(curve *c, int n, const double *p, const double *q, token *t, token *tmp, double *storage)
{
    int m = 0, i;
    for (i = 0; i < n; i++)
        if (q[i] > 0.0) { t[m].r = p[i] / q[i]; t[m].p = p[i]; t[m].q = q[i]; m++; }
    merge_sort(t, tmp, m);
    c->m = m;
    c->r = storage;
    c->pc = storage + n;
    c->qc = storage + 2 * n + 1;
    c->phi = storage + 3 * n + 2;
    c->pc[0] = c->qc[0] = 0.0;
    for (i = 0; i < m; i++) {
        c->r[i] = t[i].r;
        c->pc[i + 1] = c->pc[i] + t[i].p;
        c->qc[i + 1] = c->qc[i] + t[i].q;
        if (i == 0) c->phi[0] = 0.0;
        else c->phi[i] = c->phi[i - 1] + (isinf(c->r[i]) ? INFINITY : c->qc[i] * (c->r[i] - c->r[i - 1]));
    }
}

/* max{D >= 0 : phi(D) <= t} */
static double inverse(const curve *c, double t, int *piece)
{
    int lo = 0, hi = c->m;
    if (!(t > 0.0)) { *piece = -1; return c->r[0]; }
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (c->phi[mid] <= t) lo = mid + 1; else hi = mid;
    }
    *piece = lo;
    return (t + c->pc[lo]) / c->qc[lo];
}

/* Gamma(x) = D_1(x) - D_2(x) - 1 */
static double gamma_at(const curve *c, double x, int b, int *pieces)
{
    double next = 0.0, d = 0.0, d2 = 0.0;
    int j;
    for (j = b; j >= 1; j--) {
        d = inverse(c, x + next, &pieces[j - 1]);
        if (j == 2) d2 = d;
        next = d;
    }
    return d - d2 - 1.0;
}

/* [lo, hi] containing the root of Gamma: bisection, with interpolation once both ends lie on one linear piece */
static void bracket_root(const curve *c, int b, int *work, double *lo_out, double *hi_out)
{
    int *plow = work, *phigh = work + b, *pc = work + 2 * b;
    size_t bytes = (size_t)b * sizeof(int);
    double lo = 0.0, hi = 1.0, glo = gamma_at(c, 0.0, b, plow), ghi;
    int step = 0, interpolated = 0, usable, i;
    *lo_out = *hi_out = 0.0;
    if (glo >= 0.0) return;
    ghi = gamma_at(c, 1.0, b, phigh);
    usable = ghi >= 0.0;
    while (hi - lo > TOLERANCE && step++ < MAX_STEPS) {
        double points[2];
        int n = 1, lo_moved = 0, hi_moved = 0, inside = 1;
        int linear = usable && !interpolated && memcmp(plow, phigh, bytes) == 0;
        if (linear) {
            double root = lo + (-glo / (ghi - glo)) * (hi - lo), w = 4e-17 + root * 4.440892098500626e-16;
            points[0] = root - w; points[1] = root + w; n = 2;
        } else {
            points[0] = 0.5 * (lo + hi);
            inside = lo < points[0] && points[0] < hi;
        }
        interpolated = linear;
        for (i = 0; i < n; i++) {
            double g;
            if (linear && !(points[i] > lo && points[i] < hi)) continue;
            g = gamma_at(c, points[i], b, pc);
            if (g >= 0.0) { hi = points[i]; ghi = g; memcpy(phigh, pc, bytes); usable = hi_moved = 1; }
            else { lo = points[i]; glo = g; memcpy(plow, pc, bytes); lo_moved = 1; }
        }
        if ((linear && lo_moved && hi_moved) || !inside) break;
    }
    *lo_out = lo;
    *hi_out = hi;
}

int quota_bounds(int n, const double *P, const double *Q, const double *lo, const double *hi, int b, double margin,
                 double *out)
{
    curve lower, upper;
    size_t doubles = 4 * (size_t)n + 2 * (4 * (size_t)n + 2) + 4 * (size_t)n;
    double *pu, *qu, *Dlo = out + 2, *Dhi = out + b + 3, unused, x_lo, x_hi;
    token *t;
    int *work, i, piece;
    if (n < 1 || b < 2) return -1;
    pu = (double *)malloc(doubles * sizeof(double) + 4 * (size_t)n * sizeof(token) + 3 * (size_t)b * sizeof(int));
    if (pu == NULL) return -2;
    qu = pu + 2 * n;
    t = (token *)(pu + doubles);
    work = (int *)(t + 4 * n);

    for (i = 0; i < n; i++) {
        double w = hi[i] - lo[i], qa = Q[i], pa = P[i], qb = 0.0, pb = 0.0;
        if (w > 0.0 && Q[i] > 0.0) {
            qa = (hi[i] * Q[i] - P[i]) / w;
            if (qa < 0.0) qa = 0.0;
            if (qa > Q[i]) qa = Q[i];
            pa = lo[i] * qa;
            qb = Q[i] - qa;
            pb = P[i] - pa;
            if (pb < 0.0) pb = 0.0;
        }
        pu[2 * i] = pa; qu[2 * i] = qa;
        pu[2 * i + 1] = pb; qu[2 * i + 1] = qb;
    }
    build(&lower, n, P, Q, t, t + 2 * n, qu + 2 * n);
    build(&upper, 2 * n, pu, qu, t, t + 2 * n, qu + 2 * n + 4 * n + 2);
    if (lower.m == 0 || upper.m == 0) { free(pu); return -1; }

    bracket_root(&lower, b, work, &x_lo, &unused);
    bracket_root(&upper, b, work, &unused, &x_hi);
    x_lo = x_lo - margin < 0.0 ? 0.0 : x_lo - margin;
    x_hi = x_hi + margin > 1.0 ? 1.0 : x_hi + margin;
    out[0] = x_lo;
    out[1] = x_hi;
    Dlo[b] = Dhi[b] = 0.0;
    for (i = b - 1; i >= 1; i--) {
        double arg = x_lo + Dlo[i + 1] - margin, d = arg < 0.0 ? 0.0 : inverse(&upper, arg, &piece);
        d -= margin * (1.0 + d);
        Dlo[i] = d < 0.0 ? 0.0 : d;
        d = inverse(&lower, x_hi + Dhi[i + 1] + margin, &piece);
        if (d > (double)(b - i)) d = (double)(b - i);          /* D_j <= b - j + 1 */
        Dhi[i] = d + margin * (1.0 + d);
    }
    Dlo[0] = Dlo[1] + 1.0;
    Dhi[0] = Dhi[1] + 1.0;
    free(pu);
    return 0;
}
