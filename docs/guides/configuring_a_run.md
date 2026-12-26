# Setting up a run

Both models take one parameter dict, and any key you leave out keeps its
default. This page covers the keys you are likely to set, in the order you
would set them. {doc}`parameter_reference` lists every key with its default
and units; {doc}`advanced` covers ice sheets, routing options and solver
settings.

## A worked example

The reference range of {doc}`../getting_started/first_1d_run` under glacial
cycles, with an uplift rate that doubles halfway through the run:

```python
import matplotlib.pyplot as plt
from siim.siim1d import siim as siim1d
from siim.forcing import ela_sawtooth, uplift_step

ref = dict(L=60e3, nx=241, zELA=3000.0, beta=0.002, k_h=135.0, d=1.4,
           sigma=0.55, T=20e6, nt=20001, nt_out=1001, progress_bar=False)
T, nt = ref['T'], ref['nt']           # 20 Myr in 1 kyr steps
_, zELA = ela_sawtooth(T, nt, ela_high=3400, ela_low=2600, period=100e3)
_, U = uplift_step(T, nt, U_init=1e-3, U_final=2e-3, step_frac=0.5)

m = siim1d(ref | {'zELA': zELA, 'U': U})
m.run()

fig, ax = plt.subplots(figsize=(7, 2.5), layout='constrained')
ax.plot(m.output_times / 1e6, m.Lt_out[0] / 1e3)
ax.set(xlabel='Time (Myr)', ylabel='Terminus x (km)')
```

The plot shows the terminus position (its distance from the divide) through
time. Each 100 kyr ELA cycle swings the terminus back and forth, which at this
scale fills a band: between about 7 and 31 km before the uplift rate doubles
at 10 Myr, and between about 31 and 50 km once the range has risen, its divide
from about 3700 to 5000 m. `m.plot.profile(i=...)` draws the long profile at
any saved frame.

The 2D model takes the same forcing. `L`, `k_h`, `d` and `sigma` are 1D-only
(in 2D the catchments come from the routed network), so give a grid instead:

```python
from siim.siim2d import siim as siim2d

ref2d = {k: v for k, v in ref.items() if k not in ('L', 'nx', 'k_h', 'd', 'sigma')}
grid = {'Lx': 120e3, 'Ly': 30e3, 'nx': 121, 'ny': 31, 'seed': 0}   # 1 km cells
m2 = siim2d(ref2d | grid | {'zELA': zELA, 'U': U})
m2.run()
fig, ax = m2.plot.landscape()
```

The default ridge runs along y down the middle of the domain, so each flank is
a 60 km range like the 1D profile. On 1 km cells the run takes under half a
minute; at this spacing the carve does little.

## Domain and run length

| | 1D | 2D |
|---|---|---|
| size | `L` (m, default 50 km) | `Lx`, `Ly` (m, default 50 km each) |
| nodes | `nx` (501), or the spacing `dx` | `nx`, `ny` (201 each) |
| boundaries | `left_bc`, `right_bc`: `'base_level'` or `'reflecting'` | `boundary_status`, below |
| start | a parabola from 0 m at the outlet to 1000 m at the divide | a ridge along y, 1000 m at the crest and 0 m at the left and right edges, plus up to 100 m of noise (`noise_amplitude`, `seed`) |

The 1D profile's `x` runs from `L` (the left end, an outlet by default) down to
0 (the right end, a no-flux divide by default); at least one end must be base
level. In 2D, `boundary_status` gives the left, right, bottom and top edges in
that order, each `'fixed_value'` (a base-level outlet), `'looped'` (periodic,
set on both edges of an axis or neither) or `'core'` (closed). The default,
`['fixed_value', 'fixed_value', 'looped', 'looped']`, drains a long range to
both sides.

The run goes from `to` (default 0) to `T` (default 3 Myr) in `nt` time points
including both ends, so the step is `(T - to)/(nt - 1)`. `nt_out` (default 101)
frames are saved; in 2D it may not exceed `nt`, and in 1D `nt_out=None` saves
every step.

## Climate

| key | default | meaning |
|---|---|---|
| `zELA` | 1500 m | equilibrium-line altitude |
| `beta` | 0.01 yr⁻¹ | mass-balance gradient |
| `P` | 1 m/yr | precipitation: the runoff and the accumulation cap |
| `zT` | none | all-snow elevation; given instead of `zELA`, it sets `zELA = zT - P/beta` |

`zELA`, `P` and `zT` can each be a scalar or a length-`nt` series on the
run's clock, `linspace(to, T, nt)`; `beta` is a scalar. In 2D `zELA` can also
be a `(ny, nx)` field or an `(nt, ny, nx)` series of fields, `P` and `beta` an
`(ny, nx)` field, and `beta_abl` gives the ablation zone its own gradient
(these three need the in-house driver; {doc}`parameter_reference`). `siim.forcing` builds common histories:
`ela_sawtooth` (glacial cycles: slow build-up, fast termination),
`uplift_step` (a step change) and `interp_forcing` (any piecewise-linear
history). Each returns
`(t, series)` and takes the run's `T`, `nt` and, for a run that does not start
at 0, `to`.

## Uplift

`U` is the rock uplift rate (m/yr, default 1 mm/yr): a scalar, a length-`nt`
series, a map, or a map per step. Maps are `(nx,)` or `(nx, nt)` in 1D and
`(ny, nx)` or `(nt, ny, nx)` in 2D. For a moving uplift wave or a plateau,
use the escarpment variant `siim.escarpment.siim_escarpment`
({ref}`escarpment-keys`).

## Erosion and sliding

Fluvial erosion is $E_f = K_o Q_f^m S^n$ with `Ko` (default 1e-6), `n`
(default 1) and `m` (default `n/2`). Glacial erosion is $E_g = c_e u_b^{\ell}$
with `ce` (default 1e-5) and the slope exponent `nu` (default 2), from which
siim derives $\ell$. `sliding_law` picks `'power'` (default), `'coulomb'` or
`'eff-exp'`; the power law's thickness scale is `lambda_p` (default 300 m), the
Coulomb law's sliding length and yield stress are `lambda_c` (default 1000 m)
and `tau_c` (default 100 kPa). {doc}`concepts` gives the equations and
{doc}`choosing_glacial_parameters` the values to use. In 1D,
`sliding_law='scale-coulomb'` and the erosion exponent `xi` (both off by
default) make sliding and erosion depend on the glacier's size. In 2D, `Ko=0`
or `ce=0` switches fluvial or glacial erosion off.

## Mode

The 1D default is mode B and the 2D default is mode C ({doc}`concepts` has the
table). In 2D:

- leave the default (`mode='C'`) for glacial troughs with real width and
  channel capture;
- use `mode='B'` for bed memory without carving, or on a grid too coarse for
  the carve to act;
- use `mode='A'` for the fastest runs, with no bed memory;
- use `mode='D'` when ice sheets and valley glaciers share the domain
  ({doc}`advanced`).

In modes C and D, `widening_rate` (η, default 15; 1 in mode D) sets how fast a
trough widens: the footprint around a glacier erodes at `1 + η` times the
centreline incision rate.

## Base level and the coast

`bl` is the water line (m, default 0) that rivers grade to and nothing erodes:
a scalar or a length-`nt` series, so a fall or rise in sea level can be driven
the way `ela_sawtooth` drives the ELA. In 2D, `bl` can be a dict with one datum per outlet
edge, such as `{'left': 0, 'right': 400}` (unlisted edges stay at 0); every
node then grades to the datum of the outlet its basin drains to, and a corner
shared by two outlets takes the left or right edge's value.

When `bl` falls, an ice-free outlet at or below the old water line drops with it
and sends a knickpoint upstream; the coast is taken to be at the edge of the
grid. When `bl` rises, the water floods the outlet, and rock below it comes
back up at the outlet's uplift rate, no higher than `bl`. Outlets standing above
`bl` are not at base level: they keep their elevation and do not follow a fall.
One kind is the high edge of a DEM. The other is an outlet under
through-flowing ice, which can rise: its bed goes up at `border_bed_uplift` (`U`
unless set) wherever the ice erodes it more slowly, and it stays where it is
when the ice leaves, even if `bl` fell meanwhile. Set `border_bed_uplift=0` to
hold it.

The rock at an outlet is ordinary bed that ice can carve below `bl`, into a
fjord. Glacial erosion fades out as the ice column nears flotation: it is
multiplied by `clip((zs - bl)/(γ·hc), 0, 1)`, where `zs` is the ice surface,
`hc = hc_over_H·H` the centreline ice depth (1.5 times the width-mean depth
`H`; {doc}`concepts`) and γ = `flotation_ramp` (default 0.1; 0 is a hard on/off
gate; keep γ ≤ 0.2). `flotation_gate=False`
removes that bound and is for diagnostics only. There is no calving. Stored
beds below `bl` are real, carved bed (bed memory); water is drawn by the plots
but never written into the outputs.

In 2D, mode A holds its edges at their initial elevation and ignores `bl`. The
analytical reference stays graded to 0, so a nonzero `bl` offsets it (siim
warns).

(initial-topography-formats)=
## Your own initial topography

`initial_topography` takes a NumPy array of shape `(nx,)` in 1D or `(ny, nx)`
in 2D, or a pandas DataFrame or CSV file with columns `x`,
`topography__elevation` (plus `y` in 2D) and optionally `time`, whose latest
value is loaded. A DataFrame or CSV also sets the grid, overriding
`nx`/`L` or `nx`/`ny`/`Lx`/`Ly`; its coordinates must be uniformly spaced, with
no missing cells in 2D, and NaN or nodata values are refused. In a 2D array,
row 0 is the `bottom` edge and column 0 the `left`: a GeoTIFF is usually stored
north side up, so flip it first (`dem[::-1]`) or its top and bottom boundaries swap.
A table is placed
by its coordinates, in any row order: in 1D the highest `x` lands at the left
end, `x = L` (the outlet by default). An array is taken in the model's own
order, along `m.x` from `L` down to 0 in 1D. In 2D the model still
adds up to `noise_amplitude` (default 100 m) of random relief away from the
outlets: set `noise_amplitude=0` to keep a DEM exactly, or an integer `seed` to
reproduce the noise.

(restarting-a-run)=
### Restarting a run

A bed alone restarts without ice, which then regrows from zero. To continue a
2D run instead, start the next one from its end state:

```python
from siim.siim2d import siim as siim2d

cfg = {'zELA': 1000, 'nx': 81, 'ny': 81, 'Lx': 2e4, 'Ly': 2e4,
       'T': 5e5, 'nt': 251, 'seed': 0, 'progress_bar': False}   # 2 kyr steps
m1 = siim2d(cfg)
m1.run()
s = m1.restart_state()
m2 = siim2d(cfg | dict(state=s, to=s['time'], T=s['time'] + 1e6, nt=501))
m2.run()
```

With the same step size (whole years are exact) and the same forcing, `m2`
continues the run exactly, as if it had never stopped.
{meth}`siim.siim2d.siim.restart_state` states what the state carries. To start
from an ice thickness alone, pass `initial_ice_thickness` (an `(ny, nx)` array)
with `initial_topography` and `noise_amplitude=0`.

## Hillslopes, flexure and sediment (2D)

- `D` is the hillslope diffusivity (m²/yr, default 1e-3).
- `flexure=True` adds an elastic plate (effective elastic thickness
  `e_thickness`, default 35 km; 0 is Airy isostasy) that responds to erosion,
  uplift and, unless `ice_load=False`, the ice load. Along a looped axis the
  plate is periodic ({ref}`flexure-looped-edges`).
- `track_sediment` reports the eroded volume routed through the network:
  `'basin'` (or `True`) as maps, `'edge'` as the volume leaving each edge, or
  `'both'`.

## Rivers only

A run whose `zELA` lies above the whole landscape grows no ice but still runs
every ice calculation. `fluvial_only=True` skips them and gives the same
result faster. It needs `mode='B'`, and in 2D also single-flow routing, a
scalar `zELA` and none of the options that make or read ice (the full list is
under `fluvial_only` in {doc}`parameter_reference`). A run whose bed rises into
positive mass balance raises `ValueError`.

## Resolution, time step and run time

Run time grows with `nx * ny * nt`; the default 2D run takes about a minute on
a recent laptop. The carve resolves troughs only where a glacier's half-width
$\alpha_g H/2$ spans several cells: for 200 m of ice (a 1 km wide valley) that
means cells of 100 m or less. A coarser grid still runs, with the carve doing
little.

No stability condition limits the time step: erosion is solved implicitly and
the ice thickness is re-solved from the ice flux every step. The step limits
accuracy instead. The defaults use about 1 kyr (1D) and 1.2 kyr (2D); a forcing
needs many steps per cycle, and an implicit step damps oscillations, so too
long a step can weaken or hide cycling near its onset. In the first 1D run
({doc}`../getting_started/first_1d_run`) the glacier cycles at every step from
10 kyr to 250 yr, and halving the step from 1 kyr changes the period by less
than 1 %. To check your own run, halve the step and compare the statistics you
report.
