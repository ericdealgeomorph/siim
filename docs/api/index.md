# API reference

The public entry points:

- {doc}`model1d`: `siim.siim1d.siim`, the 1D profile model, and its plotter.
- {doc}`model2d`: `siim.siim2d.siim` and `siim.siim2d.load`, the 2D landscape
  model; the plotting methods; `siim.escarpment`, the rifted-margin variant.
- {doc}`analytical`: `siim.analytical`, the steady-state profiles and the
  regime map.
- {doc}`support`: `siim.forcing`, the forcing builders, and `siim.constants`,
  which holds every default.
- {doc}`fastscape`: `siim.fastscape`, the optional xsimlab adapter.

{doc}`core` documents the numerical kernels in `siim._core`. They are internal:
you do not need them to run the models.

```{toctree}
:maxdepth: 1

model1d
model2d
analytical
support
fastscape
core
```
