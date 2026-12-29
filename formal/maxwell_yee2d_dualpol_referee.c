/*
 * Offline C99 2D Dual-Polarization Vector Curl-Maxwell (TM_z and TE_z) Yee FDTD Referee
 * Milestone U8 (Gate X3 — Vector Spin-1 Wire-Grid Polarizer):
 *   - PEC cell (i, j) occupies [i, i+1] x [j, j+1]. Both polarizations enforce tangential
 *     E == 0 on all faces/vertices of PEC cells so TM_z and TE_z share the exact same
 *     wall_thick slab thickness and exact same open slit width (slit_hi - slit_lo cells):
 *     * pol_mode == 0 (TM_z, E_parallel = E_z at vertices (i, j)): Ez(i, j) == 0 whenever
 *       any of the 4 adjacent cells (i, j), (i-1, j), (i, j-1), (i-1, j-1) is PEC.
 *     * pol_mode == 1 (TE_z, E_perp = E_y at (i, j+0.5), Ex at (i+0.5, j), Hz at (i+0.5, j+0.5)):
 *       Ex(i, j) == 0 if pec[i, j] || pec[i, j-1]; Ey(i, j) == 0 if pec[i, j] || pec[i-1, j].
 * Quadratic sponge PML, steady-state time-averaged field energy and axial Poynting flux.
 * Zero external dependencies beyond standard C99 math (-lm).
 */

#include <math.h>
#include <stdlib.h>

static double dualpol_sponge_coeff(int i, int n, int pad) {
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
 *   pol_mode: 0 = TM_z (E_parallel = E_z), 1 = TE_z (E_perp = E_y, H_z)
 *   lam_cells = grid cells per wavelength (e.g. 16)
 *   barrier_x = start x index of thick PEC wall of width wall_thick cells
 *   slit_lo/slit_hi = arrays of n_slits open intervals [lo, hi) in y cells
 *   det_x = detector plane x index downstream of barrier
 *   n_periods = total optical cycles; avg_periods = final cycles averaged
 *
 * Outputs (length ny):
 *   out_e2[y] = time-averaged <|E|^2>
 *   out_sx[y] = time-averaged axial Poynting flux S_x
 */
int run_yee2d_dualpol_pec_slits(
    int pol_mode,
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
    double *out_e2,
    double *out_sx
) {
    if ((pol_mode != 0 && pol_mode != 1) || nx < 16 || ny < 16 || lam_cells < 6 ||
        det_x <= barrier_x || det_x >= nx - 1 || src_x <= 1 || src_x >= barrier_x) {
        return -1;
    }
    const size_t total = (size_t)nx * (size_t)ny;
    double *damp = (double *)calloc(total, sizeof(double));
    unsigned char *pec = (unsigned char *)calloc(total, sizeof(unsigned char));
    if (!damp || !pec) {
        free(damp);
        free(pec);
        return -2;
    }

    for (int i = 0; i < nx; ++i) {
        double sx_d = dualpol_sponge_coeff(i, nx, pad);
        for (int j = 0; j < ny; ++j) {
            double sy_d = dualpol_sponge_coeff(j, ny, pad);
            damp[(size_t)i * ny + j] = exp(-(sx_d + sy_d));
        }
    }

    /* Mark thick PEC barrier cells, carving exact open slit channels. */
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
        out_e2[j] = 0.0;
        out_sx[j] = 0.0;
    }

    /* Courant number S = c * dt / dx = 0.5 (< 1/sqrt(2) ~= 0.7071). */
    const double S = 0.5;
    const double pi = 3.14159265358979323846;
    const double omega = 2.0 * pi * S / (double)lam_cells;
    const int steps_per_period = (int)llround((double)lam_cells / S);
    const int total_steps = n_periods * steps_per_period;
    const int avg_start = (n_periods - avg_periods) * steps_per_period;
    const int ramp_steps = 2 * steps_per_period;
    int avg_count = 0;

    if (pol_mode == 0) {
        /* TM_z: (Ez, Hx, Hy), Ez == 0 on PEC wall cells. */
        double *ez = (double *)calloc(total, sizeof(double));
        double *hx = (double *)calloc(total, sizeof(double));
        double *hy = (double *)calloc(total, sizeof(double));
        if (!ez || !hx || !hy) {
            free(ez); free(hx); free(hy); free(damp); free(pec);
            return -2;
        }

        for (int n = 0; n < total_steps; ++n) {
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
            for (int i = 1; i < nx - 1; ++i) {
                const size_t row = (size_t)i * ny;
                const size_t row_m = (size_t)(i - 1) * ny;
                for (int j = 1; j < ny - 1; ++j) {
                    const size_t idx = row + j;
                    if (pec[idx] || pec[row_m + j] || pec[row + j - 1] || pec[row_m + j - 1]) {
                        ez[idx] = 0.0;
                        continue;
                    }
                    ez[idx] = ez[idx] * damp[idx] +
                        S * ((hy[idx] - hy[row_m + j]) - (hx[idx] - hx[row + j - 1]));
                }
            }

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

            if (n >= avg_start) {
                const size_t drow = (size_t)det_x * ny;
                const size_t drow_m = (size_t)(det_x - 1) * ny;
                for (int j = 0; j < ny; ++j) {
                    const double e_val = ez[drow + j];
                    const double hy_avg = 0.5 * (hy[drow + j] + hy[drow_m + j]);
                    out_e2[j] += e_val * e_val;
                    out_sx[j] += -e_val * hy_avg;
                }
                ++avg_count;
            }
        }

        free(ez);
        free(hx);
        free(hy);
    } else {
        /*
         * TE_z: (Ex, Ey, Hz), staggered Yee grid:
         *   Hz(i, j) at (i + 0.5, j + 0.5)
         *   Ex(i, j) at (i + 0.5, j)     -> tangential to x-parallel slit plates
         *   Ey(i, j) at (i, j + 0.5)     -> normal to x-parallel slit plates (TEM mode!)
         * PEC cell (i, j) covers [i, i+1] x [j, j+1]:
         *   Ex(i, j) = 0 if pec[i, j] || pec[i, j-1]
         *   Ey(i, j) = 0 if pec[i, j] || pec[i-1, j]
         */
        double *ex = (double *)calloc(total, sizeof(double));
        double *ey = (double *)calloc(total, sizeof(double));
        double *hz = (double *)calloc(total, sizeof(double));
        if (!ex || !ey || !hz) {
            free(ex); free(ey); free(hz); free(damp); free(pec);
            return -2;
        }

        for (int n = 0; n < total_steps; ++n) {
            /* 1. Faraday update: dHz/dt = -(dEy/dx - dEx/dy). */
            for (int i = 0; i < nx - 1; ++i) {
                const size_t row = (size_t)i * ny;
                const size_t row_p = (size_t)(i + 1) * ny;
                for (int j = 0; j < ny - 1; ++j) {
                    const size_t idx = row + j;
                    if (pec[idx]) {
                        hz[idx] = 0.0;
                        continue;
                    }
                    hz[idx] = hz[idx] * damp[idx] -
                        S * ((ey[row_p + j] - ey[idx]) - (ex[row + j + 1] - ex[idx]));
                }
            }

            /* 2. Ampere update: dEx/dt = +dHz/dy, dEy/dt = -dHz/dx. */
            for (int i = 0; i < nx - 1; ++i) {
                const size_t row = (size_t)i * ny;
                for (int j = 1; j < ny - 1; ++j) {
                    const size_t idx = row + j;
                    if (pec[idx] || pec[row + j - 1]) {
                        ex[idx] = 0.0;
                        continue;
                    }
                    ex[idx] = ex[idx] * damp[idx] + S * (hz[idx] - hz[row + j - 1]);
                }
            }
            for (int i = 1; i < nx - 1; ++i) {
                const size_t row = (size_t)i * ny;
                const size_t row_m = (size_t)(i - 1) * ny;
                for (int j = 0; j < ny - 1; ++j) {
                    const size_t idx = row + j;
                    if (pec[idx] || pec[row_m + j]) {
                        ey[idx] = 0.0;
                        continue;
                    }
                    ey[idx] = ey[idx] * damp[idx] - S * (hz[idx] - hz[row_m + j]);
                }
            }

            /* 3. Smooth raised-cosine soft plane-wave Ey source. */
            double env = 1.0;
            if (n < ramp_steps) {
                env = 0.5 * (1.0 - cos(pi * (double)n / (double)ramp_steps));
            }
            const double src_val = env * sin(omega * (double)n);
            const size_t srow = (size_t)src_x * ny;
            const size_t srow_m = (size_t)(src_x - 1) * ny;
            for (int j = pad; j < ny - pad; ++j) {
                if (!pec[srow + j] && !pec[srow_m + j]) {
                    ey[srow + j] += src_val;
                }
            }

            /* 4. Accumulate steady-state <|E|^2> and axial Poynting flux S_x = <Ey * Hz>. */
            if (n >= avg_start) {
                const size_t drow = (size_t)det_x * ny;
                const size_t drow_m = (size_t)(det_x - 1) * ny;
                for (int j = 1; j < ny - 1; ++j) {
                    const double ey_val = ey[drow + j];
                    const double ex_avg = 0.25 * (
                        ex[drow + j] + ex[drow + j + 1] +
                        ex[drow_m + j] + ex[drow_m + j + 1]
                    );
                    const double hz_avg = 0.5 * (hz[drow + j] + hz[drow_m + j]);
                    out_e2[j] += ey_val * ey_val + ex_avg * ex_avg;
                    out_sx[j] += ey_val * hz_avg;
                }
                ++avg_count;
            }
        }

        free(ex);
        free(ey);
        free(hz);
    }

    if (avg_count > 0) {
        const double inv = 1.0 / (double)avg_count;
        for (int j = 0; j < ny; ++j) {
            out_e2[j] *= inv;
            out_sx[j] *= inv;
        }
    }

    free(damp);
    free(pec);
    return avg_count;
}
