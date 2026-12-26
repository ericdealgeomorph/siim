# Outputs, plots and saved runs

## 1D arrays

The 1D model stores NumPy arrays. Spatial arrays have shape `(nx, n_frames)`
along `m.x` (m), which runs from `L` down to 0; `m.output_times` (yr) and
`m.zELA_out` (m) have one entry per frame.

| attribute | units | meaning |
|---|---|---|
| `z_out`, `zb_out` | m | ice-surface elevation; channel-floor bed elevation |
| `H_out` | m | width-mean ice thickness |
| `Qg_out`, `Qf_out` | m³/yr | ice and water discharge |
| `erosion_rate_out` | m/yr | erosion rate |
| `tau_out`, `ub_out` | Pa, m/yr | basal shear stress, sliding speed |
| `B_out` | m/yr | mass balance |
| `zo_out`, `xd_out` | m | divide elevation and position, shape `(n_sides, n_frames)` |
| `Lt_out`, `zLt_out` | m | terminus position and elevation, shape `(n_sides, n_frames)`; NaN when ice-free |

The 1D model has no `save`; keep its arrays with NumPy (`np.savez`).

## 2D arrays

`m.ds_out` is an in-memory xarray Dataset with coordinates `x`, `y` (m) and
`time` (yr). The attributes below are NumPy arrays of shape
`(n_frames, ny, nx)` taken from it, with `m.output_times` (yr). Row 0 is the
`bottom` edge (`y = 0`) and column 0 the `left`.

| attribute | units | meaning |
|---|---|---|
| `z_out` | m | ice-surface elevation |
| `zb_out` | m | channel-floor bed elevation |
| `H_out` | m | width-mean ice thickness |
| `area_out` | m² | drainage area |
| `Qg_out`, `Qf_out` | m³/yr | ice and water discharge |
| `erosion_rate_out` | m/yr | erosion rate |
| `denudation_out` | m | rock removed in the step, carving and the drop of an outlet under a falling `bl` included |
| `receivers_out`, `stack_out`, `basin_out` | | receiver of each cell, routing order, basin id |
| `lengths_out` | m | distance to the receiver |
| `rebound_out` | m | flexural displacement (`flexure=True`) |
| `sediment_flux_out`, `eroded_volume_out` | m³ | sediment passing each cell per step, and its running total (`track_sediment='basin'`) |
| `sediment_edge_flux_out`, `sediment_edge_cumulative_out` | m³ | sediment leaving each edge per step, and its total, shape `(n_frames, 4)` (`track_sediment='edge'`) |
| `hc_cell_out`, `channel_out` | | mode D: per-cell channel-floor ratio, and the channel (`True`) or sheet class |
| `closure_Qg_out`, `closure_H_out` | m³/yr, m | the closure's own flux and thickness (`save_closure_pair=True`) |

Optional arrays are missing or `None` in runs that do not make them. The
sediment-edge arrays run over the edges `['left', 'right', 'bottom', 'top']`
and read NaN on an edge that is not an outlet. In modes B to D the stored topography is the bed, and
`z_out = zb_out + hc_over_H*H_out` (`hc_cell_out*H_out` in mode D); in mode A
it is the ice surface, with the bed kept as a separate field.

**netCDF.** `m.ds_out.to_netcdf('run.nc')` writes the run to netCDF (it needs
`scipy` or `netCDF4`). Every variable carries its `units`, `long_name` and
`siim_name`, the attribute above that it becomes; the file's own attributes give
`siim_mode`, `siim_version` and, as JSON, every parameter at the value the run used,
so `siim(json.loads(ds.attrs['siim_parameters']))` builds the same model. A `null`
follows from another parameter (`mu` from `nu`). A run without a `seed` starts from
new random relief each time, so set one if you want the same landscape again. Three
things to put back yourself: an `initial_topography` passed as an array or DataFrame is a list there (use
`np.asarray`), arrays over 10 000 values are noted by shape only, and a start
`state` is not stored.

| variable in `ds_out` | attribute |
|---|---|
| `topography__elevation` | `zb_out` in modes B to D, `z_out` in mode A |
| `glacial_spl__bedrock_surface` | `zb_out` (mode A only) |
| `glacial_spl__ice_thickness` | `H_out` |
| `glacial_flow__ice_flux`, `glacial_flow__water_flux` | `Qg_out`, `Qf_out` |
| `glacial_flow__area` | `area_out` |
| `glacial_flow__receivers_2d`, `glacial_flow__stack_2d`, `glacial_flow__basin_ids` | `receivers_out`, `stack_out`, `basin_out` |
| `glacial_spl__erosion_rate`, `glacial_spl__denudation` | `erosion_rate_out`, `denudation_out` |
| `sediment__flux`, `sediment__cumulative` | `sediment_flux_out`, `eroded_volume_out` |
| `sediment__edge_flux`, `sediment__edge_cumulative` | `sediment_edge_flux_out`, `sediment_edge_cumulative_out` |
| `flexure__rebound` | `rebound_out` |
| `glacial_spl__hc_cell`, `glacial_spl__channel` | `hc_cell_out`, `channel_out` |
| `glacial_spl__closure_ice_flux`, `glacial_spl__closure_ice_thickness` | `closure_Qg_out`, `closure_H_out` |
| `uplift__uplift` | none: the imposed uplift of each step (m) |

The ice surface of modes B to D and `lengths_out` are derived, so they are not in
the file.

**Frame timing.** Each saved frame pairs the topography at its time with the
ice thickness, fluxes and erosion of the step that follows, one `dt` later. So
on every frame but the last, `z_out` in modes B to D (the bed plus `hc·H`)
mixes the two times, and in mode A `zb_out` is one step ahead of `z_out`. The
last frame (when `nt_out` ≥ 2) is the coherent end state, the one
`m.restart_state()` returns.

**Two ice thicknesses.** `H_out` and the profile and `map` plots give the
width-mean thickness `H`. `landscape` draws the ice column instead,
`hc_over_H·H` (1.5 `H`) deep at the channel floor, so its colour bar reads
"Ice column depth".

## Saving and loading a 2D run

```python
path = m.save('run_name')          # writes model_outputs/saved_models/run_name.pkl

from siim.siim2d import load
restored = load('run_name')
```

A reloaded run carries its outputs and plotter, so you can plot without
rerunning. **The files are Python pickles: load only files you trust**, because
unpickling can run code before siim can check the file. `load` rebuilds the
model from the saved parameter dict under the installed version's defaults, so
a key the run left unset takes today's default (`load` warns when the saving
version differs); the stored outputs are unchanged. Files the parameters point
to, such as an initial-topography CSV, must still exist.

Relative paths go under `model_outputs/` in the working directory: `images/`,
`movies/` and `saved_models/`. An absolute path is used as given.

## Plotting

Every model carries a plotter at `m.plot`. Most methods take the frame `i`
(default `-1`, the last) and return Matplotlib objects. The static plots write
a file only when you pass `save=` or `path=`; the `animate_*` methods always
write an MP4, by default under `model_outputs/movies/`.

| method | model | returns | shows |
|---|---|---|---|
| `profile` | 1D, 2D | `(fig, axes)` | long profile; in 2D the main channel of the largest basin (`basin_rank` picks another) |
| `analytical` | 1D, 2D | `Axes` | the analytical steady state alone |
| `map(field=...)` | 2D | `Axes` | one stored raster, one pixel per cell |
| `flux(which=...)` | 2D | `Axes` | ice flux, water flux or drainage area (`'ice'`, `'water'`, `'area'`) |
| `landscape` | 2D | `(fig, ax)` | hillshaded map of bed and ice, below |
| `view_profile`, `view_map`, `view_xsection` | 2D (1D: `view_profile`) | | notebook viewers with sliders |
| `animate_profile`, `animate_map`, `animate_landscape` | 2D (1D: `animate_profile`) | | MP4 movies (need `ffmpeg`) |
| `largest_basins`, `largest_basins_history`, `sediment_history`, `hacks_law`, `steady_state` | 2D | | basin, sediment and steady-state summaries; `plot=False` returns the numbers only |

`profile` takes one field, a list, or a dict of limits:

```python
fig, axes = m.plot.profile(fields={'elevation': None, 'ice_thickness': (0, 800)})
```

In the 2D tools, `ref` is the frame from which the reference channel or the
basins are extracted. The history methods' `t_start` and `t_end` are output
indices, not years. Under `'dinf'` and `'mfd'` routing, the channel and basin
tools follow each cell's largest-weight receiver only (the primary path), so
they understate how much flux travels off it. Pass `ax=` to draw into your own
figure.

### The landscape view

`m.plot.landscape()` draws a cartographic view: terrain supersampled, smoothed
and hillshaded, with the ice drawn across each glacier's full width `α_g·H` as
a translucent veil shaded by depth. `style='raw'` draws one flat pixel per cell
instead, for inspecting the model state. Other common options:

```python
m.plot.landscape(field='bedrock')          # also 'bedrock+lakes', 'bedrock+speed'
m.plot.landscape(cross_section=10)         # add a section at y = 10 km ('mean' averages)
m.plot.landscape(z_min=0, z_max=3000)      # fix the terrain colour scale
m.plot.animate_landscape(fps=10, frames=slice(-20, None))
```

On a coarse grid a glacier narrower than three cells is drawn as a strip along
its flow path (`trunk_display='strips'`, the default; `'none'` turns them off).
Every keyword is listed in the API reference ({doc}`../api/model2d`).

### Ice speed

Speed is not stored. `m.ice_speed(i)` recomputes the surface speed and the
cross-section mean speed `Q/(alpha_g*H**2)` (m/yr) from the frame's flux and
thickness, and `landscape(field='bedrock+speed')` maps it. It is exact when the
stored flux and thickness are the closure's own pair: with
`closure_flux='cell'` and `inner_relax=1` (the mode A defaults) they are, while
the defaults of modes B to D need `save_closure_pair=True`. Otherwise, and
always under `H_diffusivity`, it is approximate and warns.
Two cautions: thick ice that covers its cell like a sheet reads slow, because
each icy cell is treated as a channel of width `α_g·H`; and under `'coulomb'`, a
few thin-ice cells near the yield stress can show very large speeds.
