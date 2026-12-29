/*
 * Offline C99 2D Vector Curl-Maxwell (TM_z) Yee FDTD Referee
 * Thick PEC conducting barrier (Ez == 0 on wall cells), quadratic sponge PML,
 * steady-state time-averaged Poynting energy <Ez^2> and axial flux <-Ez * Hy>.
 * Zero external dependencies beyond standard C99 math (-lm).
 */

#include <math.h>
#include <stdlib.h>

static double sponge_coeff(int i, int n, int pad) {
    if (pad <= 0) return 0.0;
    int d = 0;
    if (i < pad) {
        d = pad - i;
    } else if (i >= n - pad) {
        d = i - (n - pad - 1);
    }
    if (d <= 0) return 0.0;
    double s = (double)d / (double)pad;
    return 0.25 * s * s;
}

/*
 * Coordinates:
 *   x = propagation axis [0, nx), y = transverse axis [0, ny)
 *   lam_cells = grid cells per wavelength (e.g. 12)
 *   barrier_x = start x index of thick PEC wall of width wall_thick cells
 *   slit_lo/slit_hi = arrays of n_slits open intervals [lo, hi) in y cells
 *   det_x = detector plane x index downstream of barrier
 *   n_periods = total optical cycles to run; avg_periods = final cycles averaged
 *
 * Outputs (length ny):
 *   out_ez2[y] = time-averaged <Ez^2>
 *   out_sx[y]  = time-averaged axial Poynting flux <-Ez * Hy>
 */
int run_yee2d_pec_slits(
    int nx,
    int ny,
    int lam_cells,
    int barrier_x,
    int wall_thick,
    const int *slit_lo,
    const int *slit_hi,
    int n_slits,
    int src_x,
    int det_x,
    int pad,
    int n_periods,
    int avg_periods,
    double *out_ez2,
    double *out_sx
) {
    if (nx < 16 || ny < 16 || lam_cells < 6 || det_x <= barrier_x || det_x >= nx - 1) {
        return -1;
    }
    const size_t total = (size_t)nx * (size_t)ny;
    double *ez = (double *)calloc(total, sizeof(double));
    double *hx = (double *)calloc(total, sizeof(double));
    double *hy = (double *)calloc(total, sizeof(double));
    double *damp = (double *)calloc(total, sizeof(double));
    unsigned char *pec = (unsigned char *)calloc(total, sizeof(unsigned char));
    if (!ez || !hx || !hy || !damp || !pec) {
        free(ez); free(hx); free(hy); free(damp); free(pec);
        return -2;
    }

    for (int i = 0; i < nx; ++i) {
        double sx_d = sponge_coeff(i, nx, pad);
        for (int j = 0; j < ny; ++j) {
            double sy_d = sponge_coeff(j, ny, pad);
            double s = sx_d + sy_d;
            damp[(size_t)i * ny + j] = exp(-s);
        }
    }

    /* Mark thick PEC conducting wall (Ez = 0), carving exact open slit channels. */
    for (int i = barrier_x; i < barrier_x + wall_thick && i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int is_open = 0;
            for (int s = 0; s < n_slits; ++s) {
                if (j >= slit_lo[s] && j < slit_hi[s]) {
                    is_open = 1;
                    break;
                }
            }
            if (!is_open) {
                pec[(size_t)i * ny + j] = 1;
            }
        }
    }

    for (int j = 0; j < ny; ++j) {
        out_ez2[j] = 0.0;
        out_sx[j] = 0.0;
    }

    /* Courant number S = c * dt / dx = 0.5 (strictly below 1/sqrt(2) ~= 0.7071). */
    const double S = 0.5;
    const double pi = 3.14159265358979323846;
    const double omega = 2.0 * pi * S / (double)lam_cells;
    const int steps_per_period = (int)llround((double)lam_cells / S);
    const int total_steps = n_periods * steps_per_period;
    const int avg_start = (n_periods - avg_periods) * steps_per_period;
    const int ramp_steps = 2 * steps_per_period;
    int avg_count = 0;

    for (int n = 0; n < total_steps; ++n) {
        /* 1. Update Hx and Hy via discrete Faraday curl (E -> H). */
        for (int i = 0; i < nx - 1; ++i) {
            const size_t row = (size_t)i * ny;
            const size_t row_p = (size_t)(i + 1) * ny;
            for (int j = 0; j < ny - 1; ++j) {
                const size_t idx = row + j;
                const double d = damp[idx];
                hx[idx] = hx[idx] * d - S * (ez[row + j + 1] - ez[idx]);
                hy[idx] = hy[idx] * d + S * (ez[row_p + j] - ez[idx]);
            }
        }

        /* 2. Update Ez via discrete Ampere-Maxwell curl (H -> E). */
        for (int i = 1; i < nx - 1; ++i) {
            const size_t row = (size_t)i * ny;
            const size_t row_m = (size_t)(i - 1) * ny;
            for (int j = 1; j < ny - 1; ++j) {
                const size_t idx = row + j;
                if (pec[idx]) {
                    ez[idx] = 0.0;
                    continue;
                }
                ez[idx] = ez[idx] * damp[idx] +
                    S * ((hy[idx] - hy[row_m + j]) - (hx[idx] - hx[row + j - 1]));
            }
        }

        /* 3. Smooth raised-cosine soft plane-wave source (avoids shock transients). */
        double env = 1.0;
        if (n < ramp_steps) {
            env = 0.5 * (1.0 - cos(pi * (double)n / (double)ramp_steps));
        }
        const double src_val = env * sin(omega * (double)n);
        const size_t srow = (size_t)src_x * ny;
        for (int j = pad; j < ny - pad; ++j) {
            if (!pec[srow + j]) {
                ez[srow + j] += src_val;
            }
        }

        /* 4. Accumulate steady-state time-averaged intensity and axial Poynting flux. */
        if (n >= avg_start) {
            const size_t drow = (size_t)det_x * ny;
            const size_t drow_m = (size_t)(det_x - 1) * ny;
            for (int j = 0; j < ny; ++j) {
                const double e_val = ez[drow + j];
                const double hy_avg = 0.5 * (hy[drow + j] + hy[drow_m + j]);
                out_ez2[j] += e_val * e_val;
                out_sx[j] += -e_val * hy_avg;
            }
            ++avg_count;
        }
    }

    if (avg_count > 0) {
        const double inv = 1.0 / (double)avg_count;
        for (int j = 0; j < ny; ++j) {
            out_ez2[j] *= inv;
            out_sx[j] *= inv;
        }
    }

    free(ez);
    free(hx);
    free(hy);
    free(damp);
    free(pec);
    return avg_count;
}
