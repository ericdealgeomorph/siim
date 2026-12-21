# Use siim's glacial processes in your own fastscape model

`siim.fastscape` packages siim's glacial physics as xsimlab processes for your
own fastscape model. It is optional: the standalone 2D model does not need it.
It needs the fastscape stack, whose Fortran backend only conda provides
({doc}`../getting_started/install`). Without `fastscape` or `xarray-simlab`,
`import siim.fastscape` raises an `ImportError`.

## The quickest path

`glacial_model()` returns a ready-to-run xsimlab `Model`: fastscape's
`basic_model` with its fluvial `spl` and `drainage` processes replaced by
siim's glacial ones.

```python
from siim.fastscape import glacial_model

model = glacial_model(mode='B')          # bed + ice thickness, single-flow routing
```

Run it like any xsimlab model. This setup repeats the first 2D run
({doc}`../getting_started/first_2d_run`) in mode B: the same ridge, plus
random relief of a tenth of its height (the process's default), the same
edges, climate and uplift:

```python
import numpy as np
import xsimlab as xs

ny, nx = 81, 81
x = np.linspace(0, 2e4, nx)
z0 = np.tile(1000 * (1 - np.abs(x - 1e4) / 1e4), (ny, 1))   # a ridge along y

ds_in = xs.create_setup(
    model=model,
    clocks={'tstep': np.linspace(0, 5e5, 251),      # 2 kyr steps
            'out': np.linspace(0, 5e5, 11)},        # 11 saved frames
    master_clock='tstep',
    input_vars={
        'grid__shape': [ny, nx],
        'grid__length': [2e4, 2e4],
        'boundary__status': ['fixed_value', 'fixed_value', 'looped', 'looped'],
        'init_topography__elevation_init': z0,
        'init_topography__seed': 0,
        'uplift__rate': 1e-3,
        'diffusion__diffusivity': 1e-3,
        'glacial_flow__runoff': 1.0,                # P
        'glacial_flow__beta': 1e-2,
        'glacial_flow__zELA': 1000.0,
        'glacial_spl__ice_thickness': np.zeros((ny, nx)),
    },
    output_vars={'topography__elevation': 'out',
                 'glacial_spl__ice_thickness': 'out'},
)
with model:
    ds_out = ds_in.xsimlab.run()
```

`model.input_vars` lists every input. Those set above, apart from
`boundary__status` (all edges fixed by default) and the seed, have no default;
the rest, such as `law__ce` or `law__sliding_law`, take siim's defaults. In
modes B and C, `topography__elevation` is the bed.

## Composing into your own model

`glacial_processes()` returns the processes to swap in, for a model you build
yourself:

```python
from fastscape.models import basic_model
from siim.fastscape import glacial_processes

model = (basic_model
         .drop_processes(['spl', 'drainage'])
         .update_processes(glacial_processes(mode='B', routing='dinf')))
```

These processes call the same step functions as the standalone 2D model, so the
physics is the same. Both helpers take:

| option | values | meaning |
|---|---|---|
| `mode` | `'B'` (default), `'A'`, `'C'` | as in {doc}`concepts`; mode D needs the standalone model |
| `carve` | `None` (off), `True`, `False` | sub-grid width carving; `mode='C'` turns it on |
| `routing` | `'single'` (default), `'multiple'`/`'mfd'`, `'infinite'`/`'dinf'` | flow routing ({doc}`advanced`); `'mfd'` is refused in mode A |
| `flexure` | `False` (default), `True` | add glacial-isostatic flexure |
| `sediment` | `False` (default), `True` | add sediment tracking |
| `trunk_surface` | `None` (off), `True`, `False` | deprecated, as in the standalone model |

The adapter routes once per step, so it cannot take the standalone model's
step-to-step damping; `glacial_model(mode='C')` is the standalone mode C, which
is undamped by default. Every process class is exported from `siim.fastscape` and can be wired
into an explicit `xs.Model({...})` or subclassed; {doc}`../api/fastscape`
documents them.
