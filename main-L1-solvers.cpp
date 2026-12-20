//*************************************************************************
//
// Programa unificado que implementa el modelo variacional TV-L1 para
// restauración de fase envuelta utilizando Variación Total ANISOTRÓPICA.
//
// Métodos numéricos incluidos:
//   1. Descenso de Gradiente Explícito (Anisotrópico)
//   2. Punto Fijo con Gauss-Seidel / SOR (Anisotrópico)
//   3. Métodos Proximales Primal-Dual de Chambolle-Pock (Anisotrópico / Isotrópico)
//
// Autores       : Ivan de Jesus May-Cen
// Lenguaje      : C++
// Librerías     : OpenCV 4, Blitz++
//
// Compilación:
//   g++ -O3 main-L1-solvers.cpp -o test `pkg-config --cflags --libs opencv4` -lblitz
//
// Ejecución:
//   ./test <imagen_ruidosa.png> BETA OMEGA L1 L2 L3 <metodo>
//
// Opciones para <metodo>:
//   0 : Descenso de Gradiente (Anisotrópico)
//   1 : Punto Fijo Gauss-Seidel (Anisotrópico)
//   2 : Punto Fijo GS-SOR (Anisotrópico)
//   3 : Primal-Dual Proximal (Anisotrópico)
//   4 : Primal-Dual Proximal (Isotrópico)
//   5 : Descenso de Gradiente (Isotropico)
//   6 : Punto fijo GS (Isotropico)
//
//*************************************************************************

#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <string>
#include <cstring>
#include <sys/time.h>
#include <blitz/array.h>

using namespace std;
using namespace cv;
using namespace blitz;

// --- PARÁMETROS GLOBALES Y DE SIMULACIÓN ---
int MAX_ITER = 500000;
double TOLERANCE = 1e-6;
double DT = 0.001;           // Paso de tiempo para Descenso de Gradiente
double BETA, OMEGA;          // BETA: Regularización numérica, OMEGA: Parámetro SOR
double LAMBDA1, LAMBDA2, LAMBDA3; // Multiplicadores de Lagrange (a1, a2, a3)

int M, rows, N, cols;
long int size_img;

// Parámetros para el Algoritmo Primal-Dual
const double tau_pd = 0.125;  // Paso Primal (tau * sigma < 1/8) 0.125
const double sigma_pd = 1.0;  // Paso Dual 1
const double theta_pd = 1.0;  // Parámetro de Extrapolación

#define INDEX(r, c, N) ((r) * (N) + (c))

// =================================================================
// MÉTRICAS CUANTITATIVAS DE EVALUACIÓN
// =================================================================

double MSE(double* P, double* Po)
{
    long int SizeImage = M * N;
    double sum_pow2difPPo = 0.0;
    for (long int idx = 0; idx < SizeImage; idx++) {
        double difPPo = P[idx] - Po[idx];
        sum_pow2difPPo += difPPo * difPPo;
    }
    return sum_pow2difPPo / (double(SizeImage));
}

double IFI(double* P, double* Po)
{
    long int SizeImage = M * N;
    double sum_pow2difPPo = 0.0, sum_pow2P = 0.0;
    for (long int idx = 0; idx < SizeImage; idx++) {
        double difPPo = P[idx] - Po[idx];
        sum_pow2difPPo += difPPo * difPPo;
        sum_pow2P += P[idx] * P[idx];
    }
    return 1.0 - (sum_pow2difPPo / sum_pow2P);
}

double NEI(double* P, double* Po)
{
    long int SizeImage = M * N;
    double sum_pow2difPPo = 0.0, sum_pow2P = 0.0, sum_pow2Po = 0.0;
    for (long int idx = 0; idx < SizeImage; idx++) {
        double difPPo = P[idx] - Po[idx];
        sum_pow2difPPo += difPPo * difPPo;
        sum_pow2P += P[idx] * P[idx];
        sum_pow2Po += Po[idx] * Po[idx];
    }
    return sqrt(sum_pow2difPPo) / (sqrt(sum_pow2P) + sqrt(sum_pow2Po));
}

void error_cuadratico(double* errorRe, double* errorIm, double* Re, double* Reo, double* Im, double* Imo)
{
    double sum_pow2difRRo = 0.0, sum_pow2difIIo = 0.0;
    long int SizeImage = M * N;

    for (long int idx = 0; idx < SizeImage; idx++) {
        double difRe = Re[idx] - Reo[idx];
        sum_pow2difRRo += difRe * difRe;
        double difIm = Im[idx] - Imo[idx];
        sum_pow2difIIo += difIm * difIm;
    }
    *errorRe = sqrt(sum_pow2difRRo / SizeImage);
    *errorIm = sqrt(sum_pow2difIIo / SizeImage);
}

void boundaryCond1(double* T1, double* T2, int renglones, int columnas)
{
    for (int c = 0; c < columnas; c++) {
        long int idx_0_c = c;
        long int idx_1_c = columnas + c;
        long int idx_rm1_c = (renglones - 1) * columnas + c;
        long int idx_rm2_c = (renglones - 2) * columnas + c;

        T1[idx_0_c] = T1[idx_1_c];
        T1[idx_rm1_c] = T1[idx_rm2_c];
        T2[idx_0_c] = T2[idx_1_c];
        T2[idx_rm1_c] = T2[idx_rm2_c];
    }
    for (int r = 0; r < renglones; r++) {
        long int idx_r_0 = r * columnas;
        long int idx_r_1 = r * columnas + 1;
        long int idx_r_cm1 = r * columnas + columnas - 1;
        long int idx_r_cm2 = r * columnas + columnas - 2;

        T1[idx_r_0] = T1[idx_r_1];
        T1[idx_r_cm1] = T1[idx_r_cm2];
        T2[idx_r_0] = T2[idx_r_1];
        T2[idx_r_cm1] = T2[idx_r_cm2];
    }
    T1[0] = T1[columnas + 1];
    T1[columnas - 1] = T1[columnas + columnas - 2];
    T1[(renglones - 1) * columnas] = T1[(renglones - 2) * columnas + 1];
    T1[(renglones - 1) * columnas + columnas - 1] = T1[(renglones - 2) * columnas + columnas - 2];

    T2[0] = T2[columnas + 1];
    T2[columnas - 1] = T2[columnas + columnas - 2];
    T2[(renglones - 1) * columnas] = T2[(renglones - 2) * columnas + 1];
    T2[(renglones - 1) * columnas + columnas - 1] = T2[(renglones - 2) * columnas + columnas - 2];
}

// Operador Proximal de la norma L1 (Shrinkage / Soft-thresholding)
double shrinkage(double x, double kappa) 
{
    return max(0.0, x - kappa) - max(0.0, -x - kappa);
}

// =================================================================
// 1. MÉTODO DE DESCENSO DE GRADIENTE (TV ANISOTRÓPICA)
// =================================================================
void WPD_L1_descenso_de_gradiente_anisotropico(double* z_re_curr, double* z_im_curr, 
                                                double* z_hat_re, double* z_hat_im, 
                                                double* z_re_next, double* z_im_next, 
                                                double* D_TV_re, double* D_TV_im, 
                                                const char* win1, Array<double, 2> dummy, Mat Imagen)
{
    int iter = 0;
    bool flag = true;
    printf("\n=== EJECUTANDO DESCENSO DE GRADIENTE (TV ANISOTRÓPICA) ===\n");

    while (flag) 
    {
        double norm_f_re = 0.0, norm_f_im = 0.0;

        for (int r = 0; r < M; r++) {
            for (int c = 0; c < N; c++) {
                int i = INDEX(r, c, N);

                // --- Término de Fidelidad L1 ---
                double fid_re = LAMBDA1 * (z_re_curr[i] - z_hat_re[i]) / sqrt((z_re_curr[i] - z_hat_re[i]) * (z_re_curr[i] - z_hat_re[i]) + BETA);
                double fid_im = LAMBDA2 * (z_im_curr[i] - z_hat_im[i]) / sqrt((z_im_curr[i] - z_hat_im[i]) * (z_im_curr[i] - z_hat_im[i]) + BETA);

                // --- Término Pitagórico L1 ---
                double r2_minus_1 = z_re_curr[i] * z_re_curr[i] + z_im_curr[i] * z_im_curr[i] - 1.0;
                double pitag_weight = LAMBDA3 * r2_minus_1 / sqrt(r2_minus_1 * r2_minus_1 + BETA);
                double pit_re = 2.0 * z_re_curr[i] * pitag_weight;
                double pit_im = 2.0 * z_im_curr[i] * pitag_weight;

                // --- Flujos Desacoplados de Variación Total Anisotrópica ---
                // Componente Real (Ejes X e Y)
                double ux_re = (c < N - 1) ? z_re_curr[INDEX(r, c + 1, N)] - z_re_curr[i] : 0;
                double uy_re = (r < M - 1) ? z_re_curr[INDEX(r + 1, c, N)] - z_re_curr[i] : 0;

                double Jx_re = ux_re / sqrt(ux_re * ux_re + BETA);
                double Jy_re = uy_re / sqrt(uy_re * uy_re + BETA);

                double ux_prev_re = (c > 0) ? z_re_curr[i] - z_re_curr[INDEX(r, c - 1, N)] : 0;
                double uy_prev_re = (r > 0) ? z_re_curr[i] - z_re_curr[INDEX(r - 1, c, N)] : 0;

                double Jx_prev_re = (c > 0) ? ux_prev_re / sqrt(ux_prev_re * ux_prev_re + BETA) : 0;
                double Jy_prev_re = (r > 0) ? uy_prev_re / sqrt(uy_prev_re * uy_prev_re + BETA) : 0;

                D_TV_re[i] = (Jx_re - Jx_prev_re) + (Jy_re - Jy_prev_re);

                // Componente Imaginaria (Ejes X e Y)
                double ux_im = (c < N - 1) ? z_im_curr[INDEX(r, c + 1, N)] - z_im_curr[i] : 0;
                double uy_im = (r < M - 1) ? z_im_curr[INDEX(r + 1, c, N)] - z_im_curr[i] : 0;

                double Jx_im = ux_im / sqrt(ux_im * ux_im + BETA);
                double Jy_im = uy_im / sqrt(uy_im * uy_im + BETA);

                double ux_prev_im = (c > 0) ? z_im_curr[i] - z_im_curr[INDEX(r, c - 1, N)] : 0;
                double uy_prev_im = (r > 0) ? z_im_curr[i] - z_im_curr[INDEX(r - 1, c, N)] : 0;

                double Jx_prev_im = (c > 0) ? ux_prev_im / sqrt(ux_prev_im * ux_prev_im + BETA) : 0;
                double Jy_prev_im = (r > 0) ? uy_prev_im / sqrt(uy_prev_im * uy_prev_im + BETA) : 0;

                D_TV_im[i] = (Jx_im - Jx_prev_im) + (Jy_im - Jy_prev_im);

                // Evaluaciones de Gradiente
                double grad_re = (-D_TV_re[i] + fid_re + pit_re);
                double grad_im = (-D_TV_im[i] + fid_im + pit_im);

                // Paso de Descenso
                z_re_next[i] = z_re_curr[i] - DT * grad_re;
                z_im_next[i] = z_im_curr[i] - DT * grad_im;

                norm_f_re += (z_re_next[i] - z_re_curr[i]) * (z_re_next[i] - z_re_curr[i]);
                norm_f_im += (z_im_next[i] - z_im_curr[i]) * (z_im_next[i] - z_im_curr[i]);
            }
        }

        double error_f_re = sqrt(norm_f_re / size_img);
        double error_f_im = sqrt(norm_f_im / size_img);

        for (int i = 0; i < size_img; i++) {
            z_re_curr[i] = z_re_next[i];
            z_im_curr[i] = z_im_next[i];
        }

        if (iter % 100 == 0) {
            printf("Iter Aniso GD: %d | Error L1 Re: %.6f | Im: %.6f\n", iter, error_f_re, error_f_im);
            for (int r = 0; r < M; r++) {
                for (int c = 0; c < N; c++) {
                    long int idx = INDEX(r, c, N);
                    dummy(r, c) = (atan2(z_im_curr[idx], z_re_curr[idx]) + M_PI) / (2.0 * M_PI);
                }
            }
            imshow(win1, Imagen); waitKey(1);
        }

        if (iter >= MAX_ITER || (error_f_re < TOLERANCE && error_f_im < TOLERANCE)) {
            flag = false;
        }
        iter++;
    }
    printf("Proceso GD Anisotrópico finalizado en %d iteraciones.\n", iter);
}

// =================================================================
// 2. MÉTODO DE PUNTO FIJO GAUSS-SEIDEL / GS-SOR (TV ANISOTRÓPICA)
// =================================================================
void WPD_L1_punto_fijo_GS_anisotropico(double* z_re, double* z_im, 
                                       double* z_hat_re, double* z_hat_im, 
                                       const char* win1, Array<double, 2> dummy, Mat Imagen, 
                                       double *z_re_k, double *z_im_k, 
                                       double *z_re_0, double *z_im_0, 
                                       bool usar_sor)
{
    double Ax_re, Ay_re, Bx_re, By_re;
    double Ax_im, Ay_im, Bx_im, By_im;
    double Wf_re, Wf_im, Wp;
    double num_re, num_im, den_re, den_im;
    double err_re, err_im;
    int max_fp_iter = MAX_ITER;
    int n_gs_inner = 5;   
    int iter = 0;
    bool flag = true;

    if (usar_sor) {
        printf("\n=== EJECUTANDO PUNTO FIJO GS-SOR (TV ANISOTRÓPICA, OMEGA=%.3f) ===\n", OMEGA);
    } else {
        printf("\n=== EJECUTANDO PUNTO FIJO GAUSS-SEIDEL (TV ANISOTRÓPICA) ===\n");
    }

    while (flag) 
    {
        boundaryCond1(z_re, z_im, M, N);

        memcpy(z_re_k, z_re, size_img * sizeof(double));
        memcpy(z_im_k, z_im, size_img * sizeof(double));
        memcpy(z_re_0, z_re, size_img * sizeof(double));
        memcpy(z_im_0, z_im, size_img * sizeof(double));

        for (int gs = 0; gs < n_gs_inner; gs++) {
            for (int r = 1; r < M - 1; r++) {
                for (int c = 1; c < N - 1; c++) {
                    int i = INDEX(r, c, N);

                    long int idx_rp1_c = INDEX(r + 1, c, N);
                    long int idx_rm1_c = INDEX(r - 1, c, N);
                    long int idx_r_cp1 = INDEX(r, c + 1, N);
                    long int idx_r_cm1 = INDEX(r, c - 1, N);

                    // Coeficientes de Difusividad Desacoplados (Anisotrópicos)
                    double Ux_re = z_re[idx_r_cp1] - z_re[i];
                    double Uy_re = z_re[idx_rp1_c] - z_re[i];
                    Ax_re = 1.0 / sqrt(Ux_re * Ux_re + BETA);
                    Ay_re = 1.0 / sqrt(Uy_re * Uy_re + BETA);

                    double Ux_prev_re = z_re[i] - z_re[idx_r_cm1];
                    double Uy_prev_re = z_re[i] - z_re[idx_rm1_c];
                    Bx_re = 1.0 / sqrt(Ux_prev_re * Ux_prev_re + BETA);
                    By_re = 1.0 / sqrt(Uy_prev_re * Uy_prev_re + BETA);

                    double Ux_im = z_im[idx_r_cp1] - z_im[i];
                    double Uy_im = z_im[idx_rp1_c] - z_im[i];
                    Ax_im = 1.0 / sqrt(Ux_im * Ux_im + BETA);
                    Ay_im = 1.0 / sqrt(Uy_im * Uy_im + BETA);

                    double Ux_prev_im = z_im[i] - z_im[idx_r_cm1];
                    double Uy_prev_im = z_im[i] - z_im[idx_rm1_c];
                    Bx_im = 1.0 / sqrt(Ux_prev_im * Ux_prev_im + BETA);
                    By_im = 1.0 / sqrt(Uy_prev_im * Uy_prev_im + BETA);

                    // Pesos L1 de Fidelidad y Restricción
                    Wf_re = 1.0 / sqrt((z_re[i] - z_hat_re[i]) * (z_re[i] - z_hat_re[i]) + BETA);
                    Wf_im = 1.0 / sqrt((z_im[i] - z_hat_im[i]) * (z_im[i] - z_hat_im[i]) + BETA);

                    double r2m1 = z_re[i] * z_re[i] + z_im[i] * z_im[i] - 1.0;
                    Wp = 1.0 / sqrt(r2m1 * r2m1 + BETA);
                    double mod_k2 = z_re[i] * z_re[i] + z_im[i] * z_im[i];

                    // Actualización Implícita Anisotrópica (Parte Real)
                    den_re = (Ax_re + Ay_re + Bx_re + By_re) + (LAMBDA1 * Wf_re) + (2.0 * LAMBDA3 * Wp * mod_k2);
                    num_re = (LAMBDA1 * Wf_re * z_hat_re[i]) + (2.0 * LAMBDA3 * Wp * z_re[i]) 
                             + Ax_re * z_re[idx_r_cp1] + Ay_re * z_re[idx_rp1_c] 
                             + Bx_re * z_re_k[idx_r_cm1] + By_re * z_re_k[idx_rm1_c];

                    double GS_re_next = num_re / den_re;
                    if (usar_sor) {
                        z_re[i] = (1.0 - OMEGA) * z_re[i] + OMEGA * GS_re_next;
                    } else {
                        z_re[i] = GS_re_next;
                    }

                    // Actualización Implícita Anisotrópica (Parte Imaginaria)
                    den_im = (Ax_im + Ay_im + Bx_im + By_im) + (LAMBDA2 * Wf_im) + (2.0 * LAMBDA3 * Wp * mod_k2);
                    num_im = (LAMBDA2 * Wf_im * z_hat_im[i]) + (2.0 * LAMBDA3 * Wp * z_im[i]) 
                             + Ax_im * z_im[idx_r_cp1] + Ay_im * z_im[idx_rp1_c] 
                             + Bx_im * z_im_k[idx_r_cm1] + By_im * z_im_k[idx_rm1_c];

                    double GS_im_next = num_im / den_im;
                    if (usar_sor) {
                        z_im[i] = (1.0 - OMEGA) * z_im[i] + OMEGA * GS_im_next;
                    } else {
                        z_im[i] = GS_im_next;
                    }
                }
            }
        }

        error_cuadratico(&err_re, &err_im, z_re, z_re_0, z_im, z_im_0);

        if (iter % 100 == 0) {
            printf("Punto Fijo Iter: %d | Error_Re: %.8f | Error_Im: %.8f\n", iter, err_re, err_im);
            for (int r = 0; r < M; r++) {
                for (int c = 0; c < N; c++) {
                    dummy(r, c) = (atan2(z_im[INDEX(r, c, N)], z_re[INDEX(r, c, N)]) + M_PI) / (2.0 * M_PI);
                }
            }
            imshow(win1, Imagen); waitKey(1);
        }

        if (iter >= max_fp_iter || (err_re < TOLERANCE && err_im < TOLERANCE)) flag = false;
        iter++;
    }
    printf("Proceso Punto Fijo Anisotrópico finalizado en %d iteraciones.\n", iter);
}

// =================================================================
// FUNCIÓN AUXILIAR PARA MEDIR EL ERROR CONJUNTO PRIMAL-DUAL
// =================================================================
double calcular_error_conjunto_PrimalDual(
    const double* u_re, const double* u_re_old,
    const double* u_im, const double* u_im_old,
    const double* px_re, const double* px_re_old,
    const double* py_re, const double* py_re_old,
    const double* px_im, const double* px_im_old,
    const double* py_im, const double* py_im_old,
    int size)
{
    double sum_diff_primal = 0.0, sum_norm_primal = 0.0;
    double sum_diff_dual = 0.0, sum_norm_dual = 0.0;
    const double eta = 1e-9;

    for (int i = 0; i < size; ++i) {
        // --- 1. Residuos Primales (A y B) ---
        double d_re = u_re[i] - u_re_old[i];
        double d_im = u_im[i] - u_im_old[i];
        sum_diff_primal += (d_re * d_re + d_im * d_im);
        sum_norm_primal += (u_re_old[i] * u_re_old[i] + u_im_old[i] * u_im_old[i]);

        // --- 2. Residuos Duales (px, py para A e Im) ---
        double d_px_re = px_re[i] - px_re_old[i];
        double d_py_re = py_re[i] - py_re_old[i];
        double d_px_im = px_im[i] - px_im_old[i];
        double d_py_im = py_im[i] - py_im_old[i];

        sum_diff_dual += (d_px_re * d_px_re + d_py_re * d_py_re + d_px_im * d_px_im + d_py_im * d_py_im);
        sum_norm_dual += (px_re_old[i] * px_re_old[i] + py_re_old[i] * py_re_old[i] + 
                          px_im_old[i] * px_im_old[i] + py_im_old[i] * py_im_old[i]);
    }

    double error_primal = sqrt(sum_diff_primal) / (sqrt(sum_norm_primal) + eta);
    double error_dual = sqrt(sum_diff_dual) / (sqrt(sum_norm_dual) + eta);

    // Retorna la norma L2 combinada
    return sqrt(error_primal * error_primal + error_dual * error_dual);
}




// =================================================================
// 3. MÉTODO PROXIMAL PRIMAL-DUAL (TV ANISOTRÓPICA & ISOTRÓPICA)
// =================================================================
void solve_TV_L1_PrimalDual_Generic(
    double* u_re, double* u_im,          
    const double* f_re, const double* f_im, 
    double* px_re, double* px_im,
    double* py_re, double* py_im,
    double* px_re_old, double* px_im_old,
    double* py_re_old, double* py_im_old,
    double* u_bar_re, double* u_bar_im,
    double* u_re_old, double* u_im_old,
    const char* win1, Array<double, 2> dummy, Mat Imagen,
    bool es_anisotropico) 
{
    double Error_re, Error_im, err_re, err_im, err_px_re, err_px_im, err_py_re, err_py_im;
    double alpha1 = LAMBDA1, alpha2 = LAMBDA2, alpha3 = LAMBDA3;
    bool flag = true;
    int iter = 0;

    memcpy(u_bar_re, u_re, size_img * sizeof(double));
    memcpy(u_bar_im, u_im, size_img * sizeof(double));
    
    if (es_anisotropico) {
        printf("\n=== EJECUTANDO ALGORITMO PROXIMAL PRIMAL-DUAL (TV ANISOTRÓPICA) ===\n");
    } else {
        printf("\n=== EJECUTANDO ALGORITMO PROXIMAL PRIMAL-DUAL (TV ISOTRÓPICA) ===\n");
    }

    while (flag) 
    {
        memcpy(u_re_old, u_re, size_img * sizeof(double));
        memcpy(u_im_old, u_im, size_img * sizeof(double));
      
        memcpy(px_re_old, px_re, size_img * sizeof(double));
        memcpy(px_im_old, px_im, size_img * sizeof(double));
        memcpy(py_re_old, py_re, size_img * sizeof(double));
        memcpy(py_im_old, py_im, size_img * sizeof(double));
        
        // 1. ACTUALIZACIÓN DUAL
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                         
                double grad_re_x = (c < cols - 1) ? (u_bar_re[idx + 1] - u_bar_re[idx]) : 0;
                double grad_re_y = (r < rows - 1) ? (u_bar_re[idx + cols] - u_bar_re[idx]) : 0;
                double grad_im_x = (c < cols - 1) ? (u_bar_im[idx + 1] - u_bar_im[idx]) : 0;
                double grad_im_y = (r < rows - 1) ? (u_bar_im[idx + cols] - u_bar_im[idx]) : 0;

                if (es_anisotropico) {
//                    // Proyección L_infinity desacoplada a [-1, 1]
//                    px_re[idx] = max(-1.0, min(1.0, px_re[idx] + sigma_pd * grad_re_x));
//                    py_re[idx] = max(-1.0, min(1.0, py_re[idx] + sigma_pd * grad_re_y));

//                    px_im[idx] = max(-1.0, min(1.0, px_im[idx] + sigma_pd * grad_im_x));
//                    py_im[idx] = max(-1.0, min(1.0, py_im[idx] + sigma_pd * grad_im_y));
                    
                    // CORRECCIÓN: Proyección L_infinity exacta (componente por componente)
                    px_re[idx] = px_re[idx] / std::max(1.0, std::abs(px_re[idx]));
                    py_re[idx] = py_re[idx] / std::max(1.0, std::abs(py_re[idx]));

                    px_im[idx] = px_im[idx] / std::max(1.0, std::abs(px_im[idx]));
                    py_im[idx] = py_im[idx] / std::max(1.0, std::abs(py_im[idx]));
                } else {
                    // Proyección L2 acoplada a la bola unitaria
                    px_re[idx] += sigma_pd * grad_re_x;
                    py_re[idx] += sigma_pd * grad_re_y;
                    double norm_re = sqrt(px_re[idx] * px_re[idx] + py_re[idx] * py_re[idx]);
                    if (norm_re > 1.0) { 
                        px_re[idx] /= norm_re; 
                        py_re[idx] /= norm_re; 
                    }

                    px_im[idx] += sigma_pd * grad_im_x;
                    py_im[idx] += sigma_pd * grad_im_y;
                    double norm_im = sqrt(px_im[idx] * px_im[idx] + py_im[idx] * py_im[idx]);
                    if (norm_im > 1.0) { 
                        px_im[idx] /= norm_im; 
                        py_im[idx] /= norm_im; 
                    }
                }
            }
        }

        // 2. ACTUALIZACIÓN PRIMAL
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;

                double div_re = (c > 0 ? px_re[idx] - px_re[idx - 1] : px_re[idx]) +
                                (r > 0 ? py_re[idx] - py_re[idx - cols] : py_re[idx]);
                double div_im = (c > 0 ? px_im[idx] - px_im[idx - 1] : px_im[idx]) +
                                (r > 0 ? py_im[idx] - py_im[idx - cols] : py_im[idx]);
  
                double v_re = u_re[idx] + tau_pd * div_re;
                double v_im = u_im[idx] + tau_pd * div_im;

                // Umbralizado suave (Fidelidad L1)
                v_re = f_re[idx] + shrinkage(v_re - f_re[idx], tau_pd * alpha1);
                v_im = f_im[idx] + shrinkage(v_im - f_im[idx], tau_pd * alpha2);

                // Proyección de Restricción Pitagórica Unitaria
                double mag = v_re * v_re + v_im * v_im + 0.001;
                double s = 1.0 + shrinkage(1.0 - mag, tau_pd * alpha3) / mag;
                u_re[idx] = v_re * s;
                u_im[idx] = v_im * s;

                // 3. EXTRAPOLACIÓN (Aceleración)
                u_bar_re[idx] = u_re[idx] + theta_pd * (u_re[idx] - u_re_old[idx]);
                u_bar_im[idx] = u_im[idx] + theta_pd * (u_im[idx] - u_im_old[idx]);
                u_re[idx] = u_bar_re[idx];
                u_im[idx] = u_bar_im[idx];
            }
        }
            
//        double error_conjunto = calcular_error_conjunto_PrimalDual(
//    u_re, u_re_old, u_im, u_im_old,
//    px_re, px_re_old, py_re, py_re_old,
//    px_im, px_im_old, py_im, py_im_old, size_img);
    
        error_cuadratico(&err_re, &err_im, u_re, u_re_old, u_im, u_im_old);
//        error_cuadratico(&err_px_re, &err_py_im, px_re, px_re_old, py_im, py_im_old);
//        error_cuadratico(&err_py_re, &err_px_im, py_re, py_re_old, px_im, px_im_old);
//        
//        Error_re = err_px_re + err_py_re;
//        Error_im = err_px_im + err_py_im;
        
        if (iter % 100 == 0) {
            printf("Primal-Dual Iter: %d | Error_Re: %.8f | Error_Im: %.8f \n", iter, err_re, err_im);
            //printf("Primal-Dual Iter: %d | Error_conjunto P-D: %.8f \n", iter, error_conjunto);
            for (int r = 0; r < rows; r++) 
                for (int c = 0; c < cols; c++) 
                    dummy(r, c) = (atan2(u_im[INDEX(r, c, cols)], u_re[INDEX(r, c, cols)]) + M_PI) / (2.0 * M_PI);
            imshow(win1, Imagen); waitKey(1);
        }

        if ( iter >= MAX_ITER || err_re < TOLERANCE || err_im < TOLERANCE ) 
        //if (iter >= MAX_ITER || (error_conjunto < TOLERANCE)) 
            flag = false;
        
        iter++;
    }
    printf("Proceso Primal-Dual finalizado en %d iteraciones.\n", iter);
}


void solve_TV_L1_PrimalDual_Generic(
    double* u_re, double* u_im,          
    const double* f_re, const double* f_im, 
    double* px_re, double* px_im,
    double* py_re, double* py_im,
    double* u_bar_re, double* u_bar_im,
    double* u_re_old, double* u_im_old,
    const char* win1, Array<double, 2> dummy, Mat Imagen,
    bool es_anisotropico) 
{
    const int size = rows * cols;
    double alpha1 = LAMBDA1, alpha2 = LAMBDA2, alpha3 = LAMBDA3;
    bool flag = true;
    int iter = 0;

    // --- PASOS TEÓRICOS OPTIMIZADOS PARA CUMPLIR tau * sigma * L^2 < 1 ---
    // Para L^2 <= 8, tomamos tau = 0.20 y sigma = 0.50 (tau*sigma = 0.10 < 0.125)
    const double tau_loc = 0.125;//0.20;  
    const double sigma_loc = 1.0;//0.50; 
    const double theta_loc = 1.0;

    memcpy(u_bar_re, u_re, size * sizeof(double));
    memcpy(u_bar_im, u_im, size * sizeof(double));
    
    if (es_anisotropico) {
        printf("\n=== EJECUTANDO PRIMAL-DUAL OPTIMIZADO (TV ANISOTRÓPICA) ===\n");
    } else {
        printf("\n=== EJECUTANDO PRIMAL-DUAL OPTIMIZADO (TV ISOTRÓPICA) ===\n");
    }

    while (flag) 
    {
        memcpy(u_re_old, u_re, size * sizeof(double));
        memcpy(u_im_old, u_im, size * sizeof(double));
      
        // 1. ACTUALIZACIÓN DUAL
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                         
                // Gradientes finitos (Forward)
                double grad_re_x = (c < cols - 1) ? (u_bar_re[idx + 1] - u_bar_re[idx]) : 0.0;
                double grad_re_y = (r < rows - 1) ? (u_bar_re[idx + cols] - u_bar_re[idx]) : 0.0;
                double grad_im_x = (c < cols - 1) ? (u_bar_im[idx + 1] - u_bar_im[idx]) : 0.0;
                double grad_im_y = (r < rows - 1) ? (u_bar_im[idx + cols] - u_bar_im[idx]) : 0.0;

                // Ascenso de gradiente en el espacio dual
                px_re[idx] += sigma_loc * grad_re_x;
                py_re[idx] += sigma_loc * grad_re_y;
                px_im[idx] += sigma_loc * grad_im_x;
                py_im[idx] += sigma_loc * grad_im_y;

                if (es_anisotropico) {
                    // CORRECCIÓN: Proyección L_infinity exacta (componente por componente)
                    px_re[idx] = px_re[idx] / std::max(1.0, std::abs(px_re[idx]));
                    py_re[idx] = py_re[idx] / std::max(1.0, std::abs(py_re[idx]));

                    px_im[idx] = px_im[idx] / std::max(1.0, std::abs(px_im[idx]));
                    py_im[idx] = py_im[idx] / std::max(1.0, std::abs(py_im[idx]));
                } else {
                    // Proyección L2 acoplada a la bola unitaria puntual
                    double norm_re = sqrt(px_re[idx] * px_re[idx] + py_re[idx] * py_re[idx]);
                    if (norm_re > 1.0) { 
                        px_re[idx] /= norm_re; 
                        py_re[idx] /= norm_re; 
                    }

                    double norm_im = sqrt(px_im[idx] * px_im[idx] + py_im[idx] * py_im[idx]);
                    if (norm_im > 1.0) { 
                        px_im[idx] /= norm_im; 
                        py_im[idx] /= norm_im; 
                    }
                }
            }
        }

        // 2. ACTUALIZACIÓN PRIMAL
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;

                // Divergencia discreta (Backward differences)
                double div_re = (c > 0 ? px_re[idx] - px_re[idx - 1] : px_re[idx]) +
                                (r > 0 ? py_re[idx] - py_re[idx - cols] : py_re[idx]);
                double div_im = (c > 0 ? px_im[idx] - px_im[idx - 1] : px_im[idx]) +
                                (r > 0 ? py_im[idx] - py_im[idx - cols] : py_im[idx]);
  
                double v_re = u_re[idx] + tau_loc * div_re;
                double v_im = u_im[idx] + tau_loc * div_im;

                // Umbralizado suave (Fidelidad L1)
                v_re = f_re[idx] + shrinkage(v_re - f_re[idx], tau_loc * alpha1);
                v_im = f_im[idx] + shrinkage(v_im - f_im[idx], tau_loc * alpha2);

                // Proyección de Restricción Pitagórica Unitaria
                double mag = v_re * v_re + v_im * v_im + 1e-9;
                double s = 1.0 + shrinkage(1.0 - mag, tau_loc * alpha3) / mag;
                u_re[idx] = v_re * s;
                u_im[idx] = v_im * s;

                // 3. EXTRAPOLACIÓN SOBRE VARIABLES PRIMALES
                u_bar_re[idx] = u_re[idx] + theta_loc * (u_re[idx] - u_re_old[idx]);
                u_bar_im[idx] = u_im[idx] + theta_loc * (u_im[idx] - u_im_old[idx]);
            }
        }
            
        // Medición del residuo relativo primal
        double err_re, err_im;
        error_cuadratico(&err_re, &err_im, u_re, u_re_old, u_im, u_im_old);
        double err_max = std::max(err_re, err_im);

        if (iter % 100 == 0) {
            printf("PD Iter: %d | Error_Re: %.8f | Error_Im: %.8f \n", iter, err_re, err_im);
            for (int r = 0; r < rows; r++) 
                for (int c = 0; c < cols; c++) 
                    dummy(r, c) = (atan2(u_im[INDEX(r, c, cols)], u_re[INDEX(r, c, cols)]) + M_PI) / (2.0 * M_PI);
            imshow(win1, Imagen); waitKey(1);
        }

        if (iter >= MAX_ITER || err_max < TOLERANCE) 
            flag = false;
        
        iter++;
    }
    printf("Proceso Primal-Dual finalizado en %d iteraciones.\n", iter);
}


//**********************************
// 5 METODO
// Descenso de gradiente isotropico
//**********************************
void WPD_L1_descenso_de_gradiente(double* z_re_curr, double* z_im_curr, double* z_hat_re, double* z_hat_im, double* z_re_next, double* z_im_next, double* D_TV_re, double* D_TV_im, const char* win1, Array<double, 2> dummy, Mat Imagen)
{
    int iter = 0;
    long int size = M*N;
    bool flag = true;
    while (flag) 
    {

        double norm_f_re = 0.0, norm_f_im = 0.0;

        //TV_Divergence(z_re_curr, z_im_curr, M, N, D_TV_re, D_TV_im);

        for (int r = 0; r < M; r++) 
          for (int c = 0; c < N; c++) 
          {
            int i = INDEX(r, c, N);
            // --- Término de Fidelidad L1 ---
            double fid_re = LAMBDA1 * (z_re_curr[i] - z_hat_re[i]) / sqrt((z_re_curr[i] - z_hat_re[i])*(z_re_curr[i] - z_hat_re[i]) + BETA);
            double fid_im = LAMBDA2 * (z_im_curr[i] - z_hat_im[i]) / sqrt((z_im_curr[i] - z_hat_im[i])*(z_im_curr[i] - z_hat_im[i]) + BETA);

            // --- Término Pitagórico L1 ---
            double r2_minus_1 = z_re_curr[i]*z_re_curr[i] + z_im_curr[i]*z_im_curr[i] - 1.0;
            double pitag_weight = LAMBDA3 * r2_minus_1 / sqrt(r2_minus_1*r2_minus_1 + BETA);
            double pit_re = 2.0 * z_re_curr[i] * pitag_weight;
            double pit_im = 2.0 * z_im_curr[i] * pitag_weight;
          
            // Variacion total

            // Diferencias finitas hacia adelante para el gradiente
            double ux_re = (c < N - 1) ? z_re_curr[INDEX(r, c + 1, N)] - z_re_curr[i] : 0;
            double uy_re = (r < M - 1) ? z_re_curr[INDEX(r + 1, c, N)] - z_re_curr[i] : 0;
            
            // Magnitud del gradiente regularizada
            double mag = sqrt(ux_re * ux_re + uy_re * uy_re + BETA);
            
            // Componentes del flujo
            double Jx = ux_re / mag;
            double Jy = uy_re / mag;

            // Diferencias finitas hacia atrás para la divergencia
            double Jx_prev = (c > 0) ? (z_re_curr[i] - z_re_curr[INDEX(r, c - 1, N)]) / sqrt((z_re_curr[i] - z_re_curr[INDEX(r, c - 1, N)])*(z_re_curr[i] - z_re_curr[INDEX(r, c - 1, N)]) + BETA) : 0;
            double Jy_prev = (r > 0) ? (z_re_curr[i] - z_re_curr[INDEX(r - 1, c, N)]) / sqrt((z_re_curr[i] - z_re_curr[INDEX(r - 1, c, N)])*(z_re_curr[i] - z_re_curr[INDEX(r - 1, c, N)]) + BETA) : 0;

            D_TV_re[i] = (Jx - Jx_prev) + (Jy - Jy_prev);
            
            // Divergencia de la parte imaginaria
            
            // Diferencias finitas hacia adelante para el gradiente
            double ux_im = (c < N - 1) ? z_im_curr[INDEX(r, c + 1, N)] - z_im_curr[i] : 0;
            double uy_im = (r < M - 1) ? z_im_curr[INDEX(r + 1, c, N)] - z_im_curr[i] : 0;
            
            // Magnitud del gradiente regularizada
            mag = sqrt(ux_im * ux_im + uy_im * uy_im + BETA);
            
            // Componentes del flujo
            Jx = ux_im / mag;
            Jy = uy_im / mag;

            // Diferencias finitas hacia atrás para la divergencia
            Jx_prev = (c > 0) ? (z_im_curr[i] - z_im_curr[INDEX(r, c - 1, N)]) / sqrt((z_im_curr[i] - z_im_curr[INDEX(r, c - 1, N)])*(z_im_curr[i] - z_im_curr[INDEX(r, c - 1, N)]) + BETA) : 0;
            Jy_prev = (r > 0) ? (z_im_curr[i] - z_im_curr[INDEX(r - 1, c, N)]) / sqrt((z_im_curr[i] - z_im_curr[INDEX(r - 1, c, N)])*(z_im_curr[i] - z_im_curr[INDEX(r - 1, c, N)]) + BETA) : 0;

            D_TV_im[i] = (Jx - Jx_prev) + (Jy - Jy_prev);


            // Gradiente
            double grad_re = (-D_TV_re[i] + fid_re + pit_re);
            double grad_im = (-D_TV_im[i] + fid_im + pit_im);
            // --- Paso de Descenso de Gradiente ---
            // z_next = z_curr - DT * ( -div(grad(z)/|grad(z)|) + fid + pit )
            z_re_next[i] = z_re_curr[i] - DT * grad_re;
            z_im_next[i] = z_im_curr[i] - DT * grad_im;

            //norm_f_re += abs(grad_re);//*abs(grad_re);
            //norm_f_im += abs(grad_im);//*abs(grad_im);
            
            //para error cuadratico medio
            norm_f_re += abs(z_re_next[i]-z_re_curr[i])*abs(z_re_next[i]-z_re_curr[i]);
            norm_f_im += abs(z_im_next[i]-z_im_curr[i])*abs(z_im_next[i]-z_im_curr[i]);
        }

        double error_f_re = sqrt(norm_f_re / size);
        double error_f_im = sqrt(norm_f_im / size);
        
        // Actualización de estado
        for (int i = 0; i < size; i++) 
          {
            z_re_curr[i] = z_re_next[i];
            z_im_curr[i] = z_im_next[i];
          }



        if (iter % 100 == 0) 
        {
            printf("Iter: %d | Error L1 Re: %.6f | Im: %.6f\n", iter, error_f_re, error_f_im);
            
        for(int r = 0; r < M; r++) 
          for(int c = 0; c < N; c++) 
            {
             long int idx_r_c = r*N + c;
             dummy(r,c) = (atan2( z_im_curr[idx_r_c], z_re_curr[idx_r_c] ) + M_PI) / (2.0*M_PI);      
            }
          //dummy = (atan2( Is, Ic ) + M_PI) / (2.0*M_PI);
          imshow( win1, Imagen );        waitKey( 1 );
        }

        if (iter >= MAX_ITER || error_f_re < TOLERANCE || error_f_im < TOLERANCE) 
         {
            flag = false;
         }
        iter++;
    }
    printf("Proceso finalizado en %d iteraciones. Resultado: 'fase_filtrada_L1.png'\n", iter);
}
//***************************
// 6 METODO
// Punto fijo isotropico
//***************************
void WPD_L1_punto_fijo_GS(double* z_re, double* z_im, double* z_hat_re, double* z_hat_im, const char* win1, Array<double, 2> dummy, Mat Imagen, 
double *z_re_k,
double *z_im_k,
double *z_re_0,
double *z_im_0
)
{
  double Az_re, Bz_re, Dz_re, numIs, denIs;
  double Az_im, Bz_im, Dz_im, numIc, denIc;
  double err_re, err_im, sum_err_re, sum_err_im, Ux, Uy;
  double Wf_re, Wf_im, W_re, W_im, Wp;
  double num_re, num_im, den_re, den_im;
  int max_fp_iter = MAX_ITER;
  int n_gs_inner = 3;   // Acumulaciones (pasos) de Gauss-Seidel por cada peso actualizado
  int iter = 0;
  bool flag = true;
  long int size = M*N;

    while (flag) 
    {
    
      //condiciones de frontera Neumann para Is, Ic
      boundaryCond1( z_re, z_im, M, N );
      
      // 1. CONGELAR ESTADO: Guardamos en z^k para actualizar en z
      // y para medir error con z
      memcpy(z_re_k, z_re, size * sizeof(double));
      memcpy(z_im_k, z_im, size * sizeof(double));
      // para medir error en la iteracion
      memcpy(z_re_0, z_re, size * sizeof(double));
      memcpy(z_im_0, z_im, size * sizeof(double));

   // 3. SOLVER INTERNO: Gauss-Seidel (K acumulaciones)
   // Se resuelve el sistema lineal: H(u^k) u^{k+1} = f(u^k)
   for (int gs = 0; gs < n_gs_inner; gs++) {
      for (int r = 1; r < M-1; r++) {
          for (int c = 1; c < N-1; c++) {
             int i = INDEX(r, c, N);
                 
       long int idx_r_c = r*N + c;
       long int idx_rp1_c = (r + 1)*N + c;
       long int idx_rm1_c = (r - 1)*N + c;
       long int idx_r_cp1 = r*N + c + 1;
       long int idx_r_cm1 = r*N + c - 1; 
       long int idx_rm1_cp1 = (r - 1)*N + c + 1; 
       long int idx_rp1_cm1 = (r + 1)*N + c - 1; 
//       // procesa condiciones de frontera, eje x

            Ux = z_re[idx_rp1_c]-z_re[idx_r_c];
            Uy = z_re[idx_r_cp1]-z_re[idx_r_c];
            Az_re = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );
            Ux = z_im[idx_rp1_c]-z_im[idx_r_c];
            Uy = z_im[idx_r_cp1]-z_im[idx_r_c];
            Az_im = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );
       
            Ux = z_re[idx_r_c]-z_re[idx_rm1_c];
            Uy = z_re[idx_rm1_cp1]-z_re[idx_rm1_c];
            Bz_re = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );
            Ux = z_im[idx_r_c]-z_im[idx_rm1_c];
            Uy = z_im[idx_rm1_cp1]-z_im[idx_rm1_c];
            Bz_im = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );


//          {  /* AIc = CIc,  AIs = CIs */ 
//            Ux = Is_h[idx_rp1_c]-Is_h[idx_r_c];//Is(r+1,c) - Is(r,c);
//            Uy = Is_h[idx_r_cp1]-Is_h[idx_r_c];//Is(r,c+1) - Is(r,c);
//            CIs = 1.0 / sqrt( Ux*Ux + Uy*Uy + beta );
//            Ux = Ic_h[idx_rp1_c]-Ic_h[idx_r_c];//Ic(r+1,c) - Ic(r,c);
//            Uy = Ic_h[idx_r_cp1]-Ic_h[idx_r_c];//Ic(r,c+1) - Ic(r,c);
//            CIc = 1.0 / sqrt( Ux*Ux + Uy*Uy + beta );

            Ux = z_re[idx_rp1_cm1]-z_re[idx_r_cm1];
            Uy = z_re[idx_r_c]-z_re[idx_r_cm1];
            Dz_re = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );
            Ux = z_im[idx_rp1_cm1]-z_im[idx_r_cm1];
            Uy = z_im[idx_r_c]-z_im[idx_r_cm1];
            Dz_im = 1.0 / sqrt( Ux*Ux + Uy*Uy + BETA );

            // Pesos de Fidelidad L1: 1 / |u - u_hat|
            Wf_re = 1.0 / sqrt((z_re[i] - z_hat_re[i])*(z_re[i] - z_hat_re[i]) + BETA);
            Wf_im = 1.0 / sqrt((z_im[i] - z_hat_im[i])*(z_im[i] - z_hat_im[i]) + BETA);

                // Peso Pitagórico L1: 1 / |u^2 + v^2 - 1|
                double r2m1 = z_re[i]*z_re[i] + z_im[i]*z_im[i] - 1.0;
                Wp = 1.0 / sqrt(r2m1*r2m1 + BETA);


                    // Denominador: asegura dominancia diagonal estricta [cite: 90, 96]
                    // Termino Pitagórico linealizado: 2*L3*wp*|u_k|^2 * u_{new}
                    double mod_k2 = z_re[i]*z_re[i] + z_im[i]*z_im[i];
                    
                    den_re = (2.0*Az_re + Bz_re + Dz_re) + (LAMBDA1 * Wf_re) + (2.0 * LAMBDA3 * Wp * mod_k2);
                    // Numerador: Vecinos + Fuentes (Fidelidad + Parte del término Pitagórico)
          
                    num_re = (LAMBDA1 * Wf_re * z_hat_re[i]) + (2.0 * LAMBDA3 * Wp * z_re[i]) + Az_re*(z_re[idx_rp1_c] + z_re[idx_r_cp1]) + Bz_re*z_re_k[idx_rm1_c] + Dz_re*z_re_k[idx_r_cm1];
                    
                    z_re[i] = num_re / den_re;

//                    // --- Repetir análogamente para la parte imaginaria ---

                    den_im = (2.0*Az_im + Bz_im + Dz_im) + (LAMBDA2 * Wf_im) + (2.0 * LAMBDA3 * Wp * mod_k2);

                    num_im = (LAMBDA2 * Wf_im * z_hat_im[i]) + (2.0 * LAMBDA3 * Wp * z_im[i]) + Az_im*(z_im[idx_rp1_c] + z_im[idx_r_cp1]) + Bz_im*z_im_k[idx_rm1_c] + Dz_im*z_im_k[idx_r_cm1];
                    
                    z_im[i] = num_im / den_im;
                }
            }
        }
  //Termina Gauss-Seidel

        // 4. CONTROL Y VISUALIZACIÓN
      // calcula error de la estimación, despliega avances
      // para el modelo en L1 el error cuadratico converge mas rapido, en menos iteraciones
      //error_relativo(&err_re, &err_im, z_re, z_re_0, z_im, z_im_0);
      error_cuadratico(&err_re, &err_im, z_re, z_re_0, z_im, z_im_0);
      //error_absoluto(&err_re, &err_im, z_re, z_re_0, z_im, z_im_0);


        if (iter % 100 == 0) {
            printf("Punto fijo Iter: %d | Error_Re: %.8f, | Error_Im: %.8f \n", iter, err_re, err_im);
            for(int r = 0; r < M; r++) 
                for(int c = 0; c < N; c++) 
                    dummy(r,c) = (atan2(z_im[INDEX(r,c,N)], z_re[INDEX(r,c,N)]) + M_PI) / (2.0*M_PI);
            imshow(win1, Imagen); waitKey(1);
        }

        if (iter >= max_fp_iter || err_re < TOLERANCE || err_im < TOLERANCE) flag = false;
        iter++;
    }
    printf("Proceso finalizado en %d iteraciones. Resultado: 'fase_filtrada_L1.png'\n", iter);

}

// =================================================================
// PROGRAMA PRINCIPAL
// =================================================================

int main(int argc, char** argv) 
{
    if (argc < 7) 
    {
        cout << "Uso: " << argv[0] << " <imagen_ruidosa.png> BETA OMEGA L1 L2 L3 <metodo>" << endl;
        cout << "Métodos:" << endl;
        cout << "  0 : Descenso de Gradiente (Anisotrópico)" << endl;
        cout << "  1 : Punto Fijo Gauss-Seidel (Anisotrópico)" << endl;
        cout << "  2 : Punto Fijo GS-SOR (Anisotrópico)" << endl;
        cout << "  3 : Primal-Dual Proximal (Anisotrópico)" << endl;
        cout << "  4 : Primal-Dual Proximal (Isotrópico)" << endl;
        return -1;
    }

    char image_name[256];
    strcpy(image_name, argv[1]);
    BETA = atof(argv[2]);
    OMEGA = atof(argv[3]);
    LAMBDA1 = atof(argv[4]);
    LAMBDA2 = atof(argv[5]);
    LAMBDA3 = atof(argv[6]);
    int metodo = (argc >= 8) ? atoi(argv[7]) : 3;

    Mat img_noisy = imread(image_name, IMREAD_GRAYSCALE);
    if (img_noisy.empty()) {
        cout << "Error: No se pudo cargar la imagen: " << image_name << endl;
        return -1;
    }

    rows = img_noisy.rows;
    cols = img_noisy.cols;
    M = rows;
    N = cols;
    size_img = (long int)M * N;
    
    Array<double, 2> dummy(rows, cols);
    Mat Imagen(rows, cols, CV_64F, (unsigned char*) dummy.data());
    const char *win0 = "Imagen ruidosa";      namedWindow(win0, WINDOW_AUTOSIZE);
    const char *win1 = "Estimaciones";        namedWindow(win1, WINDOW_AUTOSIZE);

    Mat image_original = imread("wp480x640.png", IMREAD_GRAYSCALE);

    // Asignación de memoria
    double *f_re = (double *)malloc(size_img * sizeof(double));
    double *f_im = (double *)malloc(size_img * sizeof(double));
    double *u_re = (double *)malloc(size_img * sizeof(double));
    double *u_im = (double *)malloc(size_img * sizeof(double)); 
    double *u_re_next = (double *)malloc(size_img * sizeof(double));
    double *u_im_next = (double *)malloc(size_img * sizeof(double)); 
    double *D_TV_re = (double *)malloc(size_img * sizeof(double));
    double *D_TV_im = (double *)malloc(size_img * sizeof(double));

    double *u_re_k = (double *)malloc(size_img * sizeof(double));
    double *u_im_k = (double *)malloc(size_img * sizeof(double)); 
    double *u_re_0 = (double *)malloc(size_img * sizeof(double));
    double *u_im_0 = (double *)malloc(size_img * sizeof(double)); 

    double *phi_obtenida = (double *)malloc(size_img * sizeof(double));    
    double *phi_original = (double *)malloc(size_img * sizeof(double));  
    double *u_original_re = (double *)malloc(size_img * sizeof(double));
    double *u_original_im = (double *)malloc(size_img * sizeof(double));     

    double *px_re = (double *)malloc(size_img * sizeof(double));
    double *px_im = (double *)malloc(size_img * sizeof(double));
    double *py_re = (double *)malloc(size_img * sizeof(double));
    double *py_im = (double *)malloc(size_img * sizeof(double)); 
    
    double *px_re_old = (double *)malloc(size_img * sizeof(double));
    double *px_im_old = (double *)malloc(size_img * sizeof(double));
    double *py_re_old = (double *)malloc(size_img * sizeof(double));
    double *py_im_old = (double *)malloc(size_img * sizeof(double)); 
    
    memset(px_re, 0, size_img * sizeof(double));
    memset(px_im, 0, size_img * sizeof(double));
    memset(py_re, 0, size_img * sizeof(double));
    memset(py_im, 0, size_img * sizeof(double));

    double *u_bar_re = (double *)malloc(size_img * sizeof(double));
    double *u_bar_im = (double *)malloc(size_img * sizeof(double));

    // Conversión a Euler (Cartesiano)
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            long int i = INDEX(r, c, cols);
            double phase = ((double)img_noisy.data[i] / 255.0) * 2.0 * M_PI - M_PI;
            f_re[i] = cos(phase);
            f_im[i] = sin(phase);
            u_re[i] = f_re[i];
            u_im[i] = f_im[i];
            dummy(r, c) = (atan2(sin(phase), cos(phase)) + M_PI) / (2.0 * M_PI);
            
            if (!image_original.empty()) {
                phi_original[i] = ((double)image_original.at<unsigned char>(r, c) / 255.0) * 2.0 * M_PI - M_PI;
                u_original_re[i] = cos(phi_original[i]);
                u_original_im[i] = sin(phi_original[i]);  
            }
        }
    }

    imshow(win0, Imagen);

    double start_time = (double)getTickCount();
    
    // Selección del resolvedor
    switch (metodo) {
        case 0:
            WPD_L1_descenso_de_gradiente_anisotropico(u_re, u_im, f_re, f_im, u_re_next, u_im_next, D_TV_re, D_TV_im, win1, dummy, Imagen);
            break;
        case 1:
            WPD_L1_punto_fijo_GS_anisotropico(u_re, u_im, f_re, f_im, win1, dummy, Imagen, u_re_k, u_im_k, u_re_0, u_im_0, false);
            break;
        case 2:
            WPD_L1_punto_fijo_GS_anisotropico(u_re, u_im, f_re, f_im, win1, dummy, Imagen, u_re_k, u_im_k, u_re_0, u_im_0, true);
            break;
        case 3:
            //solve_TV_L1_PrimalDual_Generic(u_re, u_im, f_re, f_im, px_re, px_im, py_re, py_im, px_re_old, px_im_old, py_re_old, py_im_old, u_bar_re, u_bar_im, u_re_k, u_im_k, win1, dummy, Imagen, true);
            solve_TV_L1_PrimalDual_Generic(u_re, u_im, f_re, f_im, px_re, px_im, py_re, py_im, u_bar_re, u_bar_im, u_re_k, u_im_k, win1, dummy, Imagen, true);
            break;
        case 4:
            //solve_TV_L1_PrimalDual_Generic(u_re, u_im, f_re, f_im, px_re, px_im, py_re, py_im, px_re_old, px_im_old, py_re_old, py_im_old, u_bar_re, u_bar_im, u_re_k, u_im_k, win1, dummy, Imagen, false);
            solve_TV_L1_PrimalDual_Generic(u_re, u_im, f_re, f_im, px_re, px_im, py_re, py_im, u_bar_re, u_bar_im, u_re_k, u_im_k, win1, dummy, Imagen, false);
            break;
         case 5:
            WPD_L1_descenso_de_gradiente(u_re, u_im, f_re, f_im, u_re_k, u_im_k, D_TV_re, D_TV_im, win1, dummy, Imagen);
            break;
         case 6:
            printf("\nMETODO DE PUNTO FIJO-GS\n");
            WPD_L1_punto_fijo_GS(u_re, u_im, f_re, f_im, win1, dummy, Imagen, u_re_k, u_im_k, u_re_0, u_im_0);
            break;            
        default:
            cout << "Opción inválida. Ejecutando Primal-Dual Anisotrópico por defecto..." << endl;
            solve_TV_L1_PrimalDual_Generic(u_re, u_im, f_re, f_im, px_re, px_im, py_re, py_im, px_re_old, px_im_old, py_re_old, py_im_old, u_bar_re, u_bar_im, u_re_k, u_im_k, win1, dummy, Imagen, true);
            break;
    }

    double end_time = (double)getTickCount(); 
    cout << endl << "Tiempo total empleado: " << (end_time - start_time) / getTickFrequency() << " segundos." << endl; 
  
    // Reconstrucción final de la fase envuelta
    Mat out_img(rows, cols, CV_8UC1);
    for (int r = 0; r < M; r++) {
        for (int c = 0; c < N; c++) {
            int i = INDEX(r, c, N);
            double clean_phase = atan2(u_im[i], u_re[i]);
            out_img.data[i] = (unsigned char)(((clean_phase + M_PI) / (2.0 * M_PI)) * 255.0);
            phi_obtenida[i] = clean_phase;
        }
    }

    string out_name = "fase_filtrada_metodo_" + to_string(metodo) + "_" + string(argv[1]);
    imwrite(out_name, out_img);
    cout << "Resultado guardado exitosamente como: " << out_name << endl;

    if (!image_original.empty()) {
        cout << "\n==============================================" << endl;
        cout << "            MÉTRICAS CUANTITATIVAS            " << endl;
        cout << "==============================================" << endl;
        cout << "Parte Real    -> MSE: " << MSE(u_original_re, u_re) << " | NEI: " << NEI(u_original_re, u_re) << " | IFI: " << IFI(u_original_re, u_re) << endl;
        cout << "Parte Imag.   -> MSE: " << MSE(u_original_im, u_im) << " | NEI: " << NEI(u_original_im, u_im) << " | IFI: " << IFI(u_original_im, u_im) << endl;
        cout << "Fase Envuelta -> MSE: " << MSE(phi_original, phi_obtenida) << " | NEI: " << NEI(phi_original, phi_obtenida) << " | IFI: " << IFI(phi_original, phi_obtenida) << endl;
        cout << "==============================================" << endl;
    }

    // Liberación de memoria
    free(f_re); free(f_im);
    free(u_re); free(u_im);
    free(u_re_next); free(u_im_next);
    free(D_TV_re); free(D_TV_im);
    free(u_re_k); free(u_im_k);
    free(u_re_0); free(u_im_0);
    free(phi_original); free(phi_obtenida);
    free(u_original_re); free(u_original_im);
    free(px_re); free(px_im);
    free(py_re); free(py_im);   
    free(px_re_old); free(px_im_old);
    free(py_re_old); free(py_im_old);  
    free(u_bar_re); free(u_bar_im);
    
    return 0;
}
