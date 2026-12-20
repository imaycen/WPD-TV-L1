# TV-L1 Variational Framework for Wrapped Phase Denoising

A unified C++ implementation of the non-smooth **$\text{TV-}L^1$ variational model** for wrapped phase restoration using Total Variation (TV) regularization under the complex-domain unit-circle constraint.

## Author
* **Ivan de Jesus May-Cen**

## Implemented Numerical Methods
This program provides multiple numerical optimization schemes in both **anisotropic** and **isotropic** TV variants:

1. **Explicit Gradient Descent (GD)** – Anisotropic and Isotropic TV
2. **Fixed-Point Linearization (FP)** with Gauss–Seidel / SOR – Anisotropic and Isotropic TV
3. **Chambolle–Pock Proximal Primal–Dual (PD)** – Exact ($\beta = 0$), Anisotropic and Isotropic TV

## Requirements
* **Language:** C++ (GCC / `g++` recommended)
* **Libraries:**
  * [OpenCV 4](https://opencv.org/)
  * [Blitz++](https://github.com/blitzpp/blitz)

## Compilation
Compile the unified solver using `g++` with `-O3` optimization:

```bash
g++ -O3 main-L1-solvers.cpp -o test `pkg-config --cflags --libs opencv4` -lblitz
```

## Usage
Run the executable from the command line with the following arguments:

```bash
./test <noisy_image.png> BETA OMEGA L1 L2 L3 <method>
```

### Arguments
* `<noisy_image.png>`: Path to the input noisy wrapped-phase image.
* `BETA`: Regularization/smoothing parameter $\beta > 0$ (used by GD and FP schemes; ignored by exact PD methods).
* `OMEGA`: Relaxation factor $\omega$ for the Gauss–Seidel / SOR fixed-point solver.
* `L1`, `L2`, `L3`: Model regularization/fidelity weights ($\alpha_1, \alpha_2, \alpha_3 > 0$).
* `<method>`: Integer identifier selecting the numerical solver:

| ID | Numerical Method | TV Variant |
| :---: | :--- | :--- |
| `0` | Explicit Gradient Descent | Anisotropic |
| `1` | Fixed-Point (Gauss–Seidel) | Anisotropic |
| `2` | Fixed-Point (Gauss–Seidel / SOR) | Anisotropic |
| `3` | Proximal Primal–Dual (Chambolle–Pock) | Anisotropic |
| `4` | Proximal Primal–Dual (Chambolle–Pock) | Isotropic |
| `5` | Explicit Gradient Descent | Isotropic |
| `6` | Fixed-Point (Gauss–Seidel) | Isotropic |

### Example
To denoise an image using the **Isotropic Proximal Primal–Dual** solver (`method = 4`):

```bash
./test noisy_phase.png 0.001 1.0 0.5 0.5 5.0 4
```

## Citation
If you use this code in your research, please cite the associated paper:

> May-Cen, I. de J., Aranda, R., & Muñiz-Perez, O. (2026). *A TV-L¹ variational framework for wrapped phase denoising via exact proximal primal–dual optimization in clinical MRI*. International Journal of Combinatorial Optimization Problems and Informatics (IJCOPI).