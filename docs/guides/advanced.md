# Advanced: ice sheets, routing and solver options

Most runs never need this page. Every option here changes the simulation, not
only the picture, so compare two runs only at the same settings. The keys and
their limits are in {doc}`parameter_reference`.

## Ice sheets and valley glaciers together: mode D

The valley treatments of modes B and C (the 1.5 channel-floor datum, the
below-ELA ablation footprint, the carve) assume a glacier in a valley, with
ice-free flanks. An ice sheet fills its cells and breaks that assumption.
`mode='D'` reads every icy cell (`H > 10 m`) at every step as either a valley
channel or part of a sheet, and fades each valley treatment to its sheet form
where the ice is a sheet: the datum goes from 1.5 to 1, the ablation footprint
shrinks to the cell, and a sheet cell carves nothing.

A cell reads as a channel when its ice discharge per unit width stands well
above that of the ice in a ring around it (a few glacier half-widths out) and
its bed lies in a trough: the lowest bed within its half-width must lie below
the ring's median bed by more than `(k_B − 1)` times the ring's median ice
thickness, with `k_B = channel_bed_bar` (default 1.5; 0 turns this test off;
raising it drops shallower troughs first). A connected channel region must also
cover at least one channel width squared, $(\alpha_g H)^2$. A cell moves a fifth
of the way toward its new class each step. The run stores the class as
`channel_out` and the per-cell datum as `hc_cell_out`.

Mode D sets its own defaults where you leave them unset: `flow_routing='mfd'`
(the only routing it accepts), `routing_filter_factor=2` on sheet cells,
`widening_rate=1` and `channel_bed_bar=1.5`; everything else is as in mode C.
It needs the in-house driver, square cells, a finite `widening_rate`, and every
looped axis at least 17 cells long, and it warns on cells coarser than 2.5 km.

An ice cap with outlet glaciers, on 500 m cells:

```python
from siim.siim2d import siim as siim2d

m = siim2d({'mode': 'D', 'zELA': 1000, 'nx': 81, 'ny': 81, 'Lx': 4e4, 'Ly': 4e4,
            'T': 1e6, 'nt': 1001, 'seed': 0})          # 1 kyr steps
m.run()
fig, ax = m.plot.landscape()

icy = m.H_out[-1] > 10
print(f"{m.channel_out[-1][icy].mean():.0%} of the icy cells read as channels")
```

The default ridge rises through the ELA and grows an ice cap along its crest,
and outlet glaciers drain the cap through valleys on both flanks. After 1 Myr
about a tenth of the icy cells read as valley channels and the rest as sheet.
It runs in under half a minute.

## Flow routing (2D)

`flow_routing` picks how water and ice are routed:

- `'single'` (default): D8 steepest descent;
- `'multiple'` or `'mfd'`: to every lower neighbour, with weights
  `(S_k/S_max)**mfd_exponent` (default exponent 1);
- `'infinite'` or `'dinf'`: Tarboton's D-infinity, split between two neighbours.

Under the two multi-receiver routers the closures and the eroders read the
surface-gradient magnitude (`slope_normalise`, on for them by default). MFD needs
modes B to D, square cells and a transect `closure_flux` (the default in those
modes); it is mode D's routing, and in mode C it costs about twice the wall
time of D8 (measured at 250 m). Under MFD the carve engages only where a
glacier is wider than two cells. With `'mfd'` or `'dinf'`, `receivers_out` and
the channel and basin plots follow only the largest-weight receiver of each cell
(the primary path), while the fluxes use the full routing.

`closure_flux` sets which ice flux a cell's thickness and erosion read:
`'cell'` (its own routed flux; mode A's only option), `'transect'` (the flux
across a line one glacier width long through the cell, across the flow, so a
cell inside a broad ice body reads the flux of the whole width), or
`'transect_min'` (the same, with no neighbour counting more than the cell's own
flux; the default in modes B to D).

## Damping step-to-step flicker

The ice thickness of a bed-memory run can flip back and forth between
consecutive steps. Mode D damps that flicker by default
(`inner_damping='adaptive'`); modes B and C run undamped unless asked, and can
take the same settings. Under `'adaptive'` a cell whose update keeps reversing
sign takes only part of each update, down to 20 %, so it lags at most 4 steps,
while a cell that grows or retreats steadily is not damped. Other settings:

- `'adaptive_capped'` damps less (down to 1/3, at most 2 steps behind);
- `'omega'` moves every cell by the fraction `inner_relax` (ω) of its update
  after each of `inner_passes` evaluations per step: 1/3 over 1 pass in mode
  D, and `inner_relax=1.0, inner_passes=1` (no damping) in modes B and C.
  ω = 1/2 over 2 passes is a good smoother for B and C. Setting `inner_relax`
  selects `'omega'`.

Under `'omega'` with ω < 1, a cell the ice leaves decays over several steps and
is set bare once it is thinner than 1 m.

## Routing surfaces for ice sheets

Both options below rebuild only the surface the flow is routed on; the mass
balance and the physics keep the true surface.

### The routing filter

`routing_filter_factor` (f, default 0; 2 in mode D, where it acts on sheet
cells) routes on a thickness-weighted average of `zb + hc·H` over about f ice
thicknesses around each cell (a half-width of `max(f·H/dx − ½, 0)` cells), which
smooths the routing of a sheet. 2 is the tested setting.

(overtopping-router)=
### The overtopping router

`overtopping_router=True` (off by default) routes by the bed where a glacier
fits in its valley and by the ice surface where the ice overtops it:

```text
zs_router = max(zb, (1 − φ)·A + φ·B)
A = zb + G_σ * (hc·H)          valley form: the bed decides the route
B = G_σs * (zb + hc·H)         sheet form: the smoothed ice surface
φ = smoothstep(r; lo, hi)      the overtopping weight
r = G_σ*(hc·H·H) / G_σ*(H·Dv)  thickness-weighted ice column over valley depth
Dv = closing(zb) − zb          depth below the valley rims within a radius
```

`G` is a Gaussian low-pass of length `overtopping_sigma` (σ) or
`overtopping_sigma_sheet` (σs); the closing radius is `overtopping_radius`, and
`overtopping_band` gives `(lo, hi)`. The defaults are σ = σs = the larger of
1.5 km and 4 cells, a 10 km radius and the band (1.5, 3). It cannot be combined
with the routing filter, so set `routing_filter_factor=0` to use it in mode D.

(toe-slope-1d)=
## The 1D terminus

Near a glacier terminus the ice flux falls to zero and the steady surface slope
becomes singular. siim1d corrects the glacial slope there so the step across the
toe is exact and the terminus is not pinned to its grid cell
(`toe_slope_correction`, on by default); the divide and terminus then converge at
first order in `dx`. The last-node part of the correction applies only to a
glacier at least 5 nodes long. In mode B, `toe_bed_gate` (on by default) also
skips it where the bed at that node sits no higher than the bare reach below
it. On such an overdeepened or flat bed the node takes the uncorrected step,
which keeps the toe from amplifying into a cycle. With `xi > 0` the steady toe
sits on an overdeepening, where the gate can hold the mode-B steady state off
mode A's; the run warns, and `toe_bed_gate=False` drops the gate. Under
`'scale-coulomb'` with `xi` at most 1/6 the run turns the correction off, with
a warning. `toe_slope_correction_2d` is an experimental 2D version, off by
default.

In mode B, `H_relax_tau` (off by default) relaxes the ice thickness toward its
closure over a time τ_H, in years or `'auto'`, which damps terminus cycling and
keeps the steady state.

## Other solver settings

- `warm_start` (default `True`): the solvers start each step from the previous
  solution. Results differ from a cold start (`False`) only at solver tolerance,
  which a cycling run can amplify like any round-off.
- `parallel_erode` (default `True`; under MFD, `True` only on the TBB threading
  layer): runs the eroder in parallel with results identical to the serial one.
- `H_diffusivity` (default off): explicit diffusion of the ice thickness
  (m²/yr), in 2D in modes B and C only.
- `trunk_surface` is deprecated, off in every mode, and will be removed.
- `footprint_from_H` and `footprint_width_factor` are experimental controls of
  the below-ELA ablation footprint.

## Running the 2D model through xsimlab

`m.run(driver='xsimlab')` drives the 2D model through the optional fastscape
adapter ({doc}`fastscape_processes`) and produces the same outputs. The adapter
runs undamped, as modes B and C do by default.
Mode D, the routing filter, the overtopping router, a per-side `bl`, an
`(nt, ny, nx)` `zELA`, `state` and `initial_ice_thickness` work only on the
in-house driver; `run(hooks=...)` works only on the xsimlab one.
