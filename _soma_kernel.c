#include <math.h>
#include <stddef.h>

/* Exact IEEE-754 double equivalents of sim_m1 and sim_m2 moment/SSE accumulation.
 * Compiled strictly WITHOUT -ffast-math / unsafe floating-point flags.
 * Zero heap allocations inside loops. */

int soma_kernel_abi_version(void) {
    return 1;
}

void soma_m1_accum(
    int n_p, const double *params, const double *weights, double w_thr,
    int n_t, const double *dts, const double *ppt, double t0,
    double *mu, double *sq, double *s_out,
    int do_sse, const double *tctl, int stride, double *logw, double coef
) {
    if (!params || !weights || !mu || !sq || !s_out) return;
    if (n_p <= 0 || n_t <= 0) {
        *s_out = 0.0;
        return;
    }
    if (n_t > 1 && (!dts || !ppt)) {
        *s_out = 0.0;
        return;
    }
    if (do_sse && (!tctl || !logw || stride <= 0)) {
        do_sse = 0;
    }

    double s_acc = 0.0;
    for (int i = 0; i < n_t; ++i) {
        mu[i] = 0.0;
        sq[i] = 0.0;
    }
    for (int k = 0; k < n_p; ++k) {
        double w = weights[k];
        int use_w = (w >= w_thr);
        if (!use_w && !do_sse) continue;

        double ta = params[3 * k];
        double r_th = params[3 * k + 1];
        double tau = params[3 * k + 2];
        if (!(tau > 0.0)) continue;
        double inv_tau = -1.0 / tau;
        double cur = t0;
        double sse = 0.0;

        if (use_w) {
            s_acc += w;
            mu[0] += w * cur;
            sq[0] += w * cur * cur;
        }
        for (int i = 1; i < n_t; ++i) {
            double dt = dts[i - 1];
            if (dt < 1e-3) dt = 1e-3;
            double a = exp(dt * inv_tau);
            double t_eq = ta + r_th * ppt[i - 1];
            cur = t_eq + (cur - t_eq) * a;
            if (use_w) {
                double wc = w * cur;
                mu[i] += wc;
                sq[i] += wc * cur;
            }
            if (do_sse && (i % stride == 0)) {
                double e = cur - tctl[i];
                sse += e * e;
            }
        }
        if (do_sse) {
            logw[k] -= sse * coef;
        }
    }
    *s_out = s_acc;
}

void soma_m2_accum(
    int n_p, const double *params, const double *weights, double w_thr,
    int n_t, const double *dts, const double *ppt, double t0,
    double *mu, double *sq, double *s_out,
    int do_sse, const double *tctl, int stride, double *logw, double coef
) {
    if (!params || !weights || !mu || !sq || !s_out) return;
    if (n_p <= 0 || n_t <= 0) {
        *s_out = 0.0;
        return;
    }
    if (n_t > 1 && (!dts || !ppt)) {
        *s_out = 0.0;
        return;
    }
    if (do_sse && (!tctl || !logw || stride <= 0)) {
        do_sse = 0;
    }

    double s_acc = 0.0;
    double p0 = (ppt != NULL && n_t > 0) ? ppt[0] : 0.0;
    for (int i = 0; i < n_t; ++i) {
        mu[i] = 0.0;
        sq[i] = 0.0;
    }
    for (int k = 0; k < n_p; ++k) {
        double w = weights[k];
        int use_w = (w >= w_thr);
        if (!use_w && !do_sse) continue;

        double ta = params[5 * k];
        double r1 = params[5 * k + 1];
        double t1 = params[5 * k + 2];
        double r2 = params[5 * k + 3];
        double t2 = params[5 * k + 4];
        if (!(t1 > 0.0) || !(t2 > 0.0)) continue;
        double inv_t1 = 1.0 / t1;
        double inv_t2 = 1.0 / t2;
        double td = t0;
        double tc = ta + r2 * p0;
        if (tc > td) tc = td;
        if (tc < ta) tc = ta;
        double sse = 0.0;

        if (use_w) {
            s_acc += w;
            mu[0] += w * td;
            sq[0] += w * td * td;
        }
        for (int i = 1; i < n_t; ++i) {
            double dt = dts[i - 1];
            if (dt < 1e-3) dt = 1e-3;
            int st = (int)ceil(dt / 0.25);
            if (st < 1) st = 1;
            double h = dt / (double)st;
            double k1 = h * inv_t1;
            double k2 = h * inv_t2;
            double om1 = 1.0 - k1;
            double om2 = 1.0 - k2;
            double ui = ppt[i - 1];
            double eq = ta + r2 * ui;
            double ru = r1 * ui;
            for (int s = 0; s < st; ++s) {
                tc = tc * om2 + k2 * eq;
                td = td * om1 + k1 * (tc + ru);
            }
            if (use_w) {
                double wt = w * td;
                mu[i] += wt;
                sq[i] += wt * td;
            }
            if (do_sse && (i % stride == 0)) {
                double e = td - tctl[i];
                sse += e * e;
            }
        }
        if (do_sse) {
            logw[k] -= sse * coef;
        }
    }
    *s_out = s_acc;
}
