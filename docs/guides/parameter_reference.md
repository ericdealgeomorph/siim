# Parameter reference

Every key the 1D and 2D models accept. Keys are case-sensitive, and an unknown
key raises `ValueError`. A default written `None → x` is resolved to `x` at
construction. {doc}`configuring_a_run` explains the common keys in context; the
analytical classes document their own arguments in {doc}`../api/analytical`.

## The keys most runs set

| key | default | units | sets |
|---|---|---|---|
| `T`, `nt`, `nt_out` | `3e6`; `3000` (1D), `2501` (2D); `101` | yr | end time, time points, saved frames |
| `L` (1D); `Lx`, `Ly` (2D) | `5e4` | m | domain size |
| `nx`; `ny` (2D) | `501` (1D), `201` (2D); `201` | | nodes |
| `mode` | `'B'` (1D), `'C'` (2D) | | what the model tracks ({doc}`concepts`) |
| `zELA` | `1500` | m | equilibrium-line altitude |
| `beta` | `1e-2` | yr⁻¹ | mass-balance gradient |
| `P` | `1` | m/yr | precipitation |
| `U` | `1e-3` | m/yr | rock uplift rate |
| `Ko` | `1e-6` | | fluvial erodibility |
| `ce`, `nu` | `1e-5`, `2` | | glacial erodibility and slope exponent |
| `sliding_law`, `lambda_p` | `'power'`, `300` | m | sliding law and its thickness scale |
| `bl` | `0` | m | base level |
| `initial_topography`; `seed` (2D) | `None` | | starting surface; seed of its random relief |
| `D`, `flexure` (2D) | `1e-3`, `False` | m²/yr | hillslope diffusivity; elastic-plate flexure |

## Both models

### Grid, time and state

| key | 1D default | 2D default | units | meaning |
|---|---|---|---|---|
| `nx` | `501` | `201` | | Nodes in x. In 1D, `dx` overrides it; a CSV or DataFrame `initial_topography` sets it. |
| `to` | `0` | `0` | yr | Start time. |
| `T` | `3e6` | `3e6` | yr | End time; the clock is `linspace(to, T, nt)`. |
| `nt` | `3000` | `2501` | | Time points, both ends included. |
| `nt_out` | `101` | `101` | | Saved frames. 1D: `None` saves every step. 2D: `1 <= nt_out <= nt`. |
| `mode` | `'bedrock+ice_thickness'` | `'C'` | | `'A'`/`'ice_surface'` or `'B'`/`'bedrock+ice_thickness'`; 2D also `'C'` (B with carving) and `'D'` ({doc}`concepts`, {doc}`advanced`). |
| `initial_topography` | `None` | `None` | m | Array of shape `(nx,)` (1D) or `(ny, nx)` (2D), DataFrame or CSV path ({ref}`initial-topography-formats`). |
| `H_diffusivity` | `None` | `None` | m²/yr | Ice-thickness diffusion; `None` or `0` is off. 1D: both modes; 2D: modes B and C. |
| `progress_bar` | `True` | `True` | | Show a progress bar. |

### Climate, uplift and base level

| key | default | units | meaning |
|---|---|---|---|
| `zELA` | `None → 1500` | m | Equilibrium-line altitude: scalar or length-`nt` series; 2D also an `(ny, nx)` field or `(nt, ny, nx)` series. The analytical reference uses its minimum over time (and a field's spatial mean). |
| `zT` | `None` | m | All-snow elevation. Without `zELA` it sets `zELA = zT - P/beta`, time-varying if `P` is a series and per cell with a 2D `P` or `beta` field (a `zT` series with either field, or a `beta` field with a `P` series, is refused). |
| `beta` | `1e-2` | yr⁻¹ | Mass-balance gradient; > 0. 2D also an `(ny, nx)` field (in-house driver); the analytical reference uses its spatial mean. |
| `beta_abl` | `None` | yr⁻¹ | 2D, in-house driver: the gradient below the ELA, where melt steepens; scalar or `(ny, nx)` field, > 0. `None` uses `beta` on both sides. The analytical reference and `zT` keep `beta`. |
| `P` | `1` | m/yr | Precipitation: runoff and the accumulation cap. Scalar or length-`nt` series (the analytical reference uses its mean); 2D also an `(ny, nx)` field (in-house driver, spatial mean for the reference). |
| `U` | `1e-3` | m/yr | Rock uplift rate; shapes below. |
| `bl` | `0` | m | Base level (water line): scalar or length-`nt` series; in 2D also a per-side dict ({doc}`configuring_a_run`). Ignored by 2D mode A. |
| `flotation_gate` | `True` | | Fade glacial erosion as the ice nears flotation (modes B to D). `False` is for diagnostics only. |
| `flotation_ramp` | `0.1` | | Width γ of that fade; ≥ 0, `0` is a hard gate, intended range up to `0.2`. |
| `border_bed_uplift` | `None → U` | m/yr | Uplift of the outlet bed in modes B to D; `0` freezes it. 1D: scalar; 2D: shaped as `U` (under the escarpment wave, `None` is the wave's local rate). |

`U` takes a scalar or a length-`nt` series in both models, and a map: `(nx,)`,
`(nx, nt)` or a flat array of `nx*nt` values in row-major `(nx, nt)` order in
1D; `(ny, nx)` or `(nt, ny, nx)` in 2D.

### Fluvial and glacial physics

| key | default | units | meaning |
|---|---|---|---|
| `Ko` | `1e-6` | m^(1−3m) yr^(m−1) | Fluvial erodibility in `E = Ko*Qf**m*S**n`, `Qf` in m³/yr. In 2D, `0` turns fluvial erosion off. |
| `m` | `None → n/2` | | Fluvial discharge exponent. |
| `n` | `1` | | Fluvial slope exponent. |
| `ce` | `1e-5` | (m/yr)^(1−ℓ) | Glacial erodibility in `E = ce*ub**ell`, `ub` in m/yr. In 2D, `0` turns glacial erosion off. |
| `nu` | `2` | | Glacial slope exponent; the primary glacial exponent. |
| `ell` | `None → from nu` | | Glacial erosion exponent ℓ. Given, it sets `nu` and `mu` (and wins over `nu`, with a warning). |
| `mu` | `None → from the law` | | Flux-exponent override: changes the analytical reference and the `'eff-exp'` law; the power and Coulomb laws keep theirs and warn. |
| `sliding_law` | `'power'` | | `'power'`, `'coulomb'` or `'eff-exp'` ({doc}`concepts`); 1D also `'scale-coulomb'` (below). |
| `lambda_p` | `300` | m | Power and effective-exponent laws: the thickness at which sliding equals deformation. |
| `lambda_c` | `None → 1000` | m | Regularized-Coulomb sliding length. |
| `tau_c` | `1e5` | Pa | Yield stress of the Coulomb laws. |
| `coulomb_clamp` | `1e-12` | | Smallest relative gap the Coulomb solver keeps from its pole; between 0 and 1. |
| `Ac` | `2.5e-24` | Pa⁻³ s⁻¹ | Glen flow-law coefficient. |
| `alpha_g` | `5` | | Valley width over mean ice thickness, `W = alpha_g*H`. |
| `hc_over_H` | `None → 1.5` | | Channel-floor datum, `zs = zb + hc_over_H*H` ({doc}`concepts`); > 0. In 2D mode A it sets only the reported bed. |
| `k` | `1` | | Accumulation-profile exponent of the analytical reference. |
| `warm_start` | `True` | | Start each solve from the previous step's solution ({doc}`advanced`). |
| `fluvial_only` | `False` | | Skip the ice calculations in a run that grows no ice; same result, faster. Needs mode B (1D `'eff-exp'`: `mu > 0`). 2D also needs single-flow routing, a scalar `zELA`, the in-house driver, and none of carving, flexure, `trunk_surface`, `overtopping_router`, `routing_filter_factor`, `H_diffusivity`, `toe_slope_correction_2d`, the footprint options, `save_closure_pair` or initial ice. Raises `ValueError` if ice could form. |

Prefer `nu` over `ell` and `mu`; the exponent overrides depart from the exact
pairing of each sliding law with its analytical reference.
{doc}`choosing_glacial_parameters` explains `beta`, `ce`, `nu`, `lambda_p` and
`lambda_c`.

## 1D only

| key | default | units | meaning |
|---|---|---|---|
| `L` | `5e4` | m | Profile length. |
| `dx` | `None` | m | Node spacing; when set, `nx = int(L/dx) + 1`. |
| `left_bc` | `'base_level'` | | End at `x = L`: `'base_level'` or `'reflecting'` (no flux). At least one end is base level. |
| `right_bc` | `'reflecting'` | | End at `x = 0`, as `left_bc`. |
| `xo` | `300` | m | Head-catchment reference length. |
| `k_h` | `5` | m^(2−d) | Hack's-law coefficient, catchment area `A = k_h*x**d`. |
| `d` | `1.8` | | Hack's-law exponent. |
| `sigma` | `0.45` | | Tributary-contribution parameter. |
| `lam` | `None → d*sigma/(d*sigma+k)` | | AAR-like ratio of the analytical reference, in `[0, 1)`. |
| `cap_ice_accumulation` | `True` | | Cap accumulation at `P`. `False` is mainly for comparison with the uncapped analytical theory. |
| `floating_termini` | `True` | | Mode B: ice reaching a closed basin floats. `False` lets a grounded toe carve its overdeepening. |
| `toe_slope_correction` | `True` | | Exact glacial slope across the terminus ({ref}`toe-slope-1d`); `False` is the uncorrected step. |
| `toe_bed_gate` | `True` | | Mode B: the terminus correction's last cell is applied only where the bed there sits above the bare reach below it, which stops an overdeepened toe from oscillating. `False` is the ungated step; use it with `xi > 0`, whose toe settles on an overdeepening (the run warns). |
| `sliding_law='scale-coulomb'` | | | 1D only: Coulomb sliding whose rate depends on the glacier's size, set by `Lambda_c` and `tau_c` ({doc}`concepts`); its analytical reference is, for now, the Coulomb law's, and its terminus is covered in {ref}`toe-slope-1d`. |
| `Lambda_c` | `8.3` | | `'scale-coulomb'`: slip scale, in shear depths `tau/(rho*g)`. |
| `xi` | `0` | | Scale exponent of glacial erosion, `E = ce*(ub*(Qg/1 m³/s)**-xi)**ell`, in `[0, 1)`; not with `'eff-exp'`. |
| `H_relax_tau` | `None` | yr | Mode B: relaxes the ice thickness toward its closure over this time (`'auto'` picks one), which damps terminus cycling without moving the steady state; `None` is the instantaneous ice. |

With no `initial_topography`, the 1D profile is a parabola from 0 m at the
outlet to 1000 m at the divide (one-sided) or at the centre (two-sided). Its
arrays run in the model's x order, from `L` down to 0.

## 2D only

### Domain, routing and initial surface

| key | default | units | meaning |
|---|---|---|---|
| `Lx`, `Ly` | `5e4`, `5e4` | m | Domain size. |
| `ny` | `201` | | Nodes in y. |
| `boundary_status` | `['fixed_value', 'fixed_value', 'looped', 'looped']` | | Left, right, bottom, top edges: `'fixed_value'` (outlet), `'looped'` (both edges of an axis or neither) or `'core'` (closed); one string sets all four. At least one outlet. |
| `initial_max_elevation` | `1000` | m | Crest of the generated ridge (no `initial_topography`). |
| `noise_amplitude` | `100` | m | Random relief added to the initial surface, generated or supplied; `0` keeps a DEM exact. |
| `seed` | `None` | | Seed for that relief; set an integer to reproduce a run. |
| `state` | `None` | | A `restart_state()` dict to continue a run from ({ref}`restarting-a-run`). |
| `initial_ice_thickness` | `None` | m | An `(ny, nx)` starting `H` for modes B to D, with `initial_topography` and `noise_amplitude=0`. |
| `D` | `1e-3` | m²/yr | Hillslope diffusivity: of the bed in modes B to D, the surface in mode A. |
| `width_hack_k` | `0.2` | m^(1−2p) | Below-ELA ablation footprint width, `width_hack_k*A**width_hack_p`. |
| `width_hack_p` | `0.5` | | Exponent of that width. |
| `flow_routing` | `'single'` (`'mfd'` in mode D) | | `'single'` (D8), `'multiple'`/`'mfd'` or `'infinite'`/`'dinf'` ({doc}`advanced`). `'mfd'` needs modes B to D, square cells and a transect `closure_flux`. |
| `mfd_exponent` | `1.0` | | MFD weight exponent p in `(S_k/S_max)**p`; > 0. `inf` (or any value above 50, with a warning) sends all flow down the steepest link. |
| `slope_normalise` | `None → on for 'dinf', 'mfd'` | | Read the gradient magnitude under multi-receiver routing. `False` under `'mfd'` raises; no effect under `'single'`. |
| `closure_flux` | `None → 'transect_min'` (`'cell'` in mode A) | | Ice flux the thickness and erosion read: `'cell'`, `'transect'` or `'transect_min'` ({doc}`advanced`). |
| `parallel_erode` | `True` | | Parallel eroder, same results as serial. Under `'mfd'` the default is `True` only on the TBB threading layer. |

### Carving

| key | default | units | meaning |
|---|---|---|---|
| `carve_width` | `None → True` in modes C, D | | Sub-grid width carving. Explicit `True` needs mode B; `False` with C or D raises. |
| `widening_rate` | `15` (`1` in mode D) | | η: the footprint erodes at `1 + η` times the centreline incision. ≥ 0; `None` or `inf` widens instantly (refused in mode D). |

### Flexure, sediment and outputs

| key | default | units | meaning |
|---|---|---|---|
| `flexure` | `False` | | Elastic-plate flexure under erosion, uplift and (by default) the ice load. |
| `ice_load` | `True` | | Load the plate with the ice (each channel's cross-section `alpha_g*H**2`; a sheet cell in mode D as a slab `H`). |
| `e_thickness` | `35e3` | m | Effective elastic thickness; `0` is Airy isostasy. |
| `lithos_density` | `2800` | kg/m³ | Lithosphere density; scalar or `(ny, nx)` field. |
| `asthen_density` | `3200` | kg/m³ | Asthenosphere density. |
| `track_sediment` | `False` | | Route the eroded volume: `True`/`'basin'` (maps), `'edge'` (volume leaving each edge) or `'both'`. |
| `save_closure_pair` | `False` | | Store the closure's own flux and thickness so `ice_speed` is exact; adds about 10 % to the output (19 % in mode D). |

(flexure-looped-edges)=
#### Flexure on a looped grid

A looped axis stands for a range much longer than the domain, so the plate is
periodic along it, and a non-looped axis holds the plate flat about half a
domain width beyond its edges. With both axes looped, nothing holds the plate
flat and the mean load is fully compensated: a uniform metre of unloading
rebounds ρ_lith/ρ_asthen ≈ 0.875 m. This matters on small domains, because the
plate's flexural parameter (about 84 km at the default 35 km elastic thickness)
is longer than a typical valley-scale grid.

### Ice-sheet, routing and solver options

These are explained in {doc}`advanced`.

| key | default | units | meaning |
|---|---|---|---|
| `inner_damping` | `None → 'omega'` (undamped) in modes A, B and C; `'adaptive'` in mode D (`'omega'` if `inner_relax` is set) | | `'adaptive'`, `'adaptive_capped'` or `'omega'`. The adaptive presets need modes B to D and the in-house driver. |
| `inner_passes` | `1` | | Ice-map evaluations per step; above 1 needs modes B to D and the in-house driver. |
| `inner_relax` | under `'omega'`: `1/3` in mode D; else `1.0` | | `'omega'` update fraction ω in `(0, 1]`. Under an adaptive preset it reports the preset's floor (`0.2` for `'adaptive'`), and any other value raises. |
| `routing_filter_factor` | `0.0` (`2` in mode D) | | Routing-surface filter width f in ice thicknesses; ≥ 0. Above 0 needs modes B to D, the in-house driver, square cells and no `overtopping_router`. |
| `overtopping_router` | `False` | | Route by bed or ice surface by how far the ice overtops its valley ({ref}`overtopping-router`). Needs modes B to D, the in-house driver and square cells; not with the routing filter or `trunk_surface`. |
| `overtopping_sigma` | `None → max(1500, 4·dx)` | m | Low-pass length of the valley form and the overtopping ratio; its 4σ kernel must fit the grid. |
| `overtopping_sigma_sheet` | `None → overtopping_sigma` | m | Low-pass length of the sheet form; `0` is unfiltered. |
| `overtopping_radius` | `None → 10000` | m | Closing radius for valley depth. |
| `overtopping_band` | `None → (1.5, 3)` | | Overtopping-ratio band `(lo, hi)`, `0 <= lo < hi`. |
| `channel_bed_bar` | `None → 1.5` in mode D | | Mode D's bed bar `k_B` (≥ 0, `0` off); other modes raise. |
| `trunk_surface` | `None → False` | | Deprecated and off; to be removed. Fabricated converging routing surface (modes B, C). |
| `trunk_dip_k` | `None → 1.0` under `'mfd'`, else `0.6` | | Cross-valley dip coefficient of `trunk_surface`. |
| `toe_slope_correction_2d` | `False` | | Experimental 2D version of the 1D toe correction (in-house driver). |
| `footprint_from_H` | `False` | | Experimental: below-ELA footprint width `alpha_g*H` in place of the Hack width (in-house driver). |
| `footprint_width_factor` | `1.0` | | Experimental factor on the below-ELA footprint width (in-house driver); > 0. |
| `router_backend` | `'inhouse_d8'` | | Reserved; the only accepted value. |
| `numerics_backend` | `'inhouse'` | | Reserved; the only accepted value. |

## Input checks (2D)

The 2D model raises `ValueError` at construction for a value out of range, NaN
or infinity included: `nt >= 2` and `T > to`; `nx, ny >= 3` and `Lx, Ly > 0`;
`beta`, `nu` (or `ell`), `lambda_p`, `lambda_c`, `tau_c` > 0 (and, in the
escarpment variant, `wave_width`, `wave_velocity`); `D`, `flotation_ramp`,
`H_diffusivity` ≥ 0; with `flexure=True`, positive densities and a scalar
`e_thickness` ≥ 0; `coulomb_clamp` strictly between 0 and 1.

(escarpment-keys)=
## Escarpment variant

`siim.escarpment.siim_escarpment` takes every 2D key plus these:

| key | default | units | meaning |
|---|---|---|---|
| `uplift_type` | `'block'` | | `'block'` uses `U`; `'wave'` is a moving Gaussian uplift wave (needs `delta_h` and a scalar `U`). |
| `delta_h` | `None` | m | Uplift deposited as the wave passes. |
| `wave_width` | `2e5` | m | Gaussian 1/e half-width. |
| `wave_velocity` | `15e-3` | m/yr | Wave speed. |
| `x_escarpment` | `0` | m | Initial wave centre, from the left edge. |
| `wave_calibration` | `1` | | Multiplier on the wave's peak rate; `1` deposits `delta_h` per passage. |
| `U_inf` | `0` | m/yr | Background uplift under the wave. The analytical reference uses `U_inf + delta_h/(T - to)`. |
| `init_type` | `'sloped'` | | `'sloped'` (the ordinary surface) or `'plateau'` (needs `plateau_zo`; not with `initial_topography`). |
| `plateau_zo` | `None` | m | Plateau elevation. |
| `plateau_dz` | `1` | m | Elevation change across the plateau, which seeds the divide. |
| `plateau_frac` | `0.8` | | Fraction of the x extent the plateau occupies. |
| `plateau_w` | `1e4` | m | Escarpment transition width. |

The plateau is 0 at the left edge and `plateau_zo - plateau_dz` at the right
edge. `siim.escarpment.plateau_topography` builds the same surface for a plain
`siim2d` run, with the per-side `bl` that puts the right outlet at the plateau's
edge elevation. See {doc}`../api/model2d` for the class.
