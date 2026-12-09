# Installation

siim needs Python 3.12 or newer. Install it from PyPI:

```bash
python -m pip install siim-lem
```

This gives you the 1D and 2D models, the analytical solutions and plotting,
with NumPy, SciPy, Numba, Matplotlib, xarray, pandas and tqdm. No conda or
Fortran is needed. Check the install with a short 1D run:

```bash
python -c "from siim.siim1d import siim; siim({'T': 1e5, 'nt': 101, 'progress_bar': False}).run(); print('ok')"
```

The first run is slower than later ones because Numba compiles the kernels and
caches them. For a development checkout instead:

```bash
git clone https://github.com/ericdealgeomorph/siim.git
cd siim
python -m pip install -e .
```

Movies (the `animate_*` plot methods) also need an `ffmpeg` executable on
`PATH`; simulations and static plots do not.

## Speed: Numba threads

siim runs its kernels in parallel through Numba. Results are the same on any
threading layer, but Numba's TBB layer is faster than its built-in `workqueue`
layer, and siim uses TBB whenever Numba can load it.
`python -m pip install 'siim-lem[tbb]'` adds TBB where PyPI has a wheel
(x86_64 Linux, Windows, Intel Macs); on Apple silicon it installs nothing and
siim runs on `workqueue`. In a Linux virtual environment, Numba finds pip's TBB
library only if you point the loader at it before starting Python:

```bash
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`numba.threading_layer()` names the layer in use once a model has run.
`NUMBA_NUM_THREADS` caps the number of threads; `NUMBA_THREADING_LAYER`, set
before importing siim, picks the layer yourself.

## Optional: the fastscape adapter

To use siim's glacial processes inside your own fastscape/xsimlab model, see
{doc}`../guides/fastscape_processes`. The standalone models do not need it. The
adapter needs fastscape's Fortran backend, which only conda provides:

```bash
conda env create -f environment.yml   # from the repository; creates siim-adapter
conda activate siim-adapter
python -m pip install -e . --no-deps  # --no-deps keeps the env's pinned packages
```
