# Drag-distribution roughness model (DRM)

This repository reproduces two full-data-fit predictions reported in Supplementary Table S1 of *A drag-distribution roughness model for predicting equivalent sand-grain roughness across diverse surface morphologies*. Each prediction is recalculated from a surface-height map and its horizontal coordinates using the fitted DRM parameters supplied with the repository.

## Reproduced cases

| Table S1 No. | Surface | Grid (rows × columns) | $M$ | $k_M/k_{\mathrm{rms}}$ | Reference $k_s/k_{\mathrm{rms}}$ | DRM prediction $k_s/k_{\mathrm{rms}}$ |
|---:|---|---:|---:|---:|---:|---:|
| 208 | Yang et al. (2023), surface 3611 | 288 × 720 | 0.265141713827 | 2.690664164902 | 11.859461893276 | 11.175575757799 |
| 253 | Grit-blasted surface — Thakkar et al. (2017) | 600 × 1200 | 0.159675817997 | 1.476558091129 | 4.064157120604 | 4.901115139092 |

The reference values are taken from column F of Supplementary Table S1, and the reproduced DRM predictions correspond to column G. The $M$ values correspond to $C_M M_0$, reported in column I. All roughness values used for comparison are normalized by $k_{\mathrm{rms}}$.

## Requirements

- Python 3.12
- Python packages listed in `requirements.txt`

## Installation and execution

Run the following commands from the repository directory:

```sh
python -m pip install -r requirements.txt
python run_examples.py
```

The first run also compiles the numerical kernels and may therefore take longer.

With no arguments, the script calculates both bundled examples. To calculate a different surface, supply its NPZ file. Multiple files can be processed in one run.

```sh
python run_examples.py path/to/surface.npz
```

For each map, the first line gives the predicted `ks/krms`. The following lines give `krms`, the correlation lengths `Lx` and `Ly`, the load moments `M0` and `M`, and the normalized heights `dM/krms`, `H95/krms` and `kM/krms`. The calculation requires only the height map, its coordinates and the supplied model parameters.

## Input data and coordinate conventions

Each example uses an NPZ file containing:

- `height`: the surface-height array with shape `[ny, nx]`;
- `x`: the streamwise coordinate vector;
- `y`: the spanwise coordinate vector.

Rows correspond to the spanwise direction and columns to the streamwise direction. The flow direction is toward increasing `x` (increasing column index). Grid spacings are calculated from successive coordinate values.

The implementation casts the height array to `float32` and centres it by subtracting its arithmetic mean over the native periodic grid. The root-mean-square height of this centred field defines $k_{\mathrm{rms}}$.

## Calculate ks/krms for a new height map

1. **Prepare the grid.** Use a uniformly spaced rectangular height matrix on a periodic domain. Store one height per cell, with flow along increasing column index and the spanwise direction along rows. Supply the original heights; the program centres and filters them internally.

2. **Save the heights and coordinates.** If your map already has the NPZ layout described below, go directly to step 3. For a headerless CSV containing only the height matrix, save the following code as `prepare_map.py` beside `my_heights.csv`. Replace the example spacings with those of your map and run `python prepare_map.py`.

   ```python
   import numpy as np

   height = np.loadtxt("my_heights.csv", delimiter=",")
   ny, nx = height.shape
   dx = 0.10  # example streamwise spacing, in the same unit as height
   dy = 0.15  # example spanwise spacing, in the same unit as height
   x = np.arange(nx) * dx
   y = np.arange(ny) * dy
   np.savez_compressed("my_surface.npz", height=height, x=x, y=y)
   ```

3. **Calculate the prediction.** From the repository directory, run the command below, replacing the filename with the path to your NPZ file. Quote paths containing spaces.

   ```sh
   python run_examples.py "my_surface.npz"
   ```

4. **Read the output.** The first line gives `ks/krms`, the dimensionless predicted equivalent sand-grain roughness. The remaining lines show the filter widths, load moments and normalized drag heights used in the calculation.


## References and data access

- **Table S1 No. 208 — surface 3611.** Yang, J., Stroh, A., Lee, S., Bagheri, S., Frohnapfel, B. & Forooghi, P. (2023). Prediction of equivalent sand-grain size and identification of drag-relevant scales of roughness – a data-driven approach. *Journal of Fluid Mechanics*, **975**, A34. [https://doi.org/10.1017/jfm.2023.881](https://doi.org/10.1017/jfm.2023.881)

- **Table S1 No. 253 — grit-blasted surface (sample s8).** Thakkar, M., Busse, A. & Sandham, N. (2017). Surface correlations of hydrodynamic drag for transitionally rough engineering surfaces. *Journal of Turbulence*, **18**(2), 138–169. [https://doi.org/10.1080/14685248.2016.1258119](https://doi.org/10.1080/14685248.2016.1258119)

Both example height maps were obtained from the [Roughness Database](https://roughnessdatabase.org/).
