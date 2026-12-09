# Your first 2D run

The 2D model (`siim.siim2d`) takes the same kind of parameter dict. This run
covers a 20 km square at 250 m spacing for 500 kyr in 250 steps, a few seconds
once Numba has compiled:

```python
from siim.siim2d import siim as siim2d

m = siim2d({'zELA': 1000, 'nx': 81, 'ny': 81, 'Lx': 2e4, 'Ly': 2e4,
            'T': 5e5, 'nt': 251, 'seed': 0})
m.run()
fig, ax = m.plot.landscape()
fig.savefig('landscape.png', dpi=150)
```

![Map of the final frame: an ice cap over the central ridge, with outlet glaciers in valleys draining to the left and right edges.](../figures/first_2d_run_landscape.png)

**Where it starts.** The model builds a ridge running along y down the middle of
the domain, 1000 m at the crest and falling linearly to 0 m at the left and
right edges, plus up to 100 m of random relief (`seed` makes it reproducible).
The left and right edges are outlets at base level (0 m); the top and bottom
edges are looped (periodic), so the domain is a slice of a long range. Rock
uplifts at 1 mm/yr.

**What you see.** By 500 kyr the crest has risen above the 1000 m ELA and
carries an ice cap, shaded by ice depth, with outlet glaciers in valleys cut
toward both outlets. The run uses the 2D default, mode C: bed memory plus
carving of each glacier's sub-grid width ({doc}`../guides/concepts`). Mode C
is mode B with the carve switched on, so the model reports it as
`m.mode == 'B'` with `m.carve_width == True`. On this 250 m grid the carve
reaches only the cells next to a glacier, and only where the ice is more than
100 m thick (a half-width $\alpha_g H/2$ over one cell); troughs of real width
need finer cells (see "Resolution" in {doc}`../guides/configuring_a_run`).

`m.plot.profile()` draws the long profile of the largest basin's main channel,
with the analytical reference, and `m.plot.map(field='bedrock')` the raw bed.
The outputs are arrays of shape `(n_frames, ny, nx)`, such as `m.zb_out` (bed)
and `m.H_out` (ice thickness), also collected in the xarray Dataset `m.ds_out`
({doc}`../guides/outputs_and_io`).

## Run length and cost

The time step is `(T - to)/(nt - 1)`, and `nt_out` frames are saved (default
101). In 2D `nt_out` may not exceed `nt`, so set it when you shorten a run:
`{'T': 1e5, 'nt': 51, 'nt_out': 51}`. Run time grows with `nx * ny * nt`; the
full default run (201 × 201 nodes over 50 km, 2501 steps, 3 Myr) takes about a
minute on a recent laptop.

Next: {doc}`../guides/configuring_a_run` to set up your own run.
