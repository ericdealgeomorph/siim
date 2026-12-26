# Concepts

What siim computes, what it tracks, and how to read what it produces.

## What siim computes

Each time step, at every node (1D) or cell (2D):

1. **Mass balance.** $b = \min\big(\beta\,(z_s - z_{\rm ELA}),\ P\big)$: linear in
   the surface elevation $z_s$, with accumulation capped at the precipitation
   rate $P$ (in 1D, `cap_ice_accumulation=False` lifts the cap).
2. **Discharge.** The ice discharge $Q_g$ is $b$ accumulated downstream from the
   divide, along the profile's Hack's-law catchment in 1D and through the routed
   flow network in 2D. The water discharge $Q_f$ comes from $P$ routed the same
   way.
3. **Ice thickness.** Each glacier is a channel of width $W = \alpha_g H$, so
   with mean speed $u_b + u_d$ it carries
   $Q_g = \alpha_g H^2 (u_b + u_d)$. Here $u_d = \tfrac{2A_c}{5}\tau^3 H$ is
   the depth-mean deformation speed (Glen, $n = 3$), $\tau = \rho_i g H S$ the
   driving stress on the surface slope $S$, and $u_b$ the sliding speed from
   the sliding law. siim solves this for $H$ given $Q_g$ and $S$; there is no
   separate ice-flow solver.
4. **Sliding law** (`sliding_law`):
   - `'power'` (default): $u_b = \tfrac{2A_c}{5}\tau^3 H\,(\lambda_p/H)^2$, so
     sliding equals deformation at $H = \lambda_p$; the general-purpose law;
   - `'coulomb'`: $u_b = u_o\,(\tau/\tau_c)^3/\big(1 - (\tau/\tau_c)^3\big)$,
     with $u_o = \lambda_c\,\tfrac{2A_c}{5}\tau_c^3$: sliding grows without
     bound as the stress nears the yield stress $\tau_c$, so use it to keep the
     basal stress below $\tau_c$;
   - `'scale-coulomb'` (1D only): $u_b = u_d\,(\Lambda_c S)^{-3/2}/\big(1 -
     (\tau/\tau_c)^3\big)$, so well below yield sliding equals deformation
     where the ice is $\Lambda_c$ (`Lambda_c`, default 8.3) shear depths
     $\tau/(\rho_i g)$ thick, and sliding grows without bound near $\tau_c$
     as under `'coulomb'`;
   - `'eff-exp'`: a single-power approximation of the power law,
     $H \propto \big(Q_g/(\lambda_p^{3/2} S^3)\big)^{2/9}$, under which glacial
     erosion is a pure power of discharge and slope, $E_g = C_o Q_g^{\mu}
     S^{\nu}$, as stream power is for rivers. Use it for scaling arguments and
     comparisons with the analytical steady state, whose ice thickness takes
     this form under both the power and eff-exp laws.
5. **Erosion.** Where a node carries ice ($Q_g > 0$) it erodes by the glacial
   law $E_g = c_e\,u_b^{\ell}$; elsewhere by stream power,
   $E_f = K_o Q_f^{m} S^{n}$. Both are solved implicitly in time. In 1D,
   `xi` ($\xi$, default 0) makes glacial erosion depend on the glacier's size,
   $E_g = c_e\,\big(u_b\,(Q_g/Q_r)^{-\xi}\big)^{\ell}$ with $Q_r$ = 1 m³/s,
   under every law but `'eff-exp'`.
6. **Bed.** Uplift raises and erosion lowers the bed, $\partial z_b/\partial t
   = U - E$. In 2D, hillslope diffusion (`D`) and, optionally, flexural
   isostasy (`flexure`) act on it too.

The flow-law coefficient $A_c$ (`Ac`, default 2.5e-24) is given in Pa⁻³ s⁻¹;
siim converts it to years, so speeds are in m/yr. You set the glacial slope
exponent `nu` ($\nu$, default 2), and siim derives the erosion exponent $\ell$
from it for the chosen law:
$\ell = 3\nu/5$ for the power and eff-exp laws, $\ell = \nu/2$ for the Coulomb
laws.
{doc}`choosing_glacial_parameters` explains what $\beta$, $c_e$, $\lambda_p$
and $\lambda_c$ do and what values to use.

## What the state is: modes A to D

| `mode` | tracks | model | use it for |
|---|---|---|---|
| `'A'`, `'ice_surface'` | the ice surface alone; `H` is re-solved from it each step | 1D, 2D | the simplest and fastest runs; a carved trough heals as soon as the ice thins |
| `'B'`, `'bedrock+ice_thickness'` | the bed `zb` and the ice thickness `H` | 1D default; 2D | **bed memory**: overdeepenings persist after the ice retreats |
| `'C'` | as B, plus sub-grid width carving | 2D default | glacial troughs of real width, and channel capture |
| `'D'` | as C, with each cell read as valley glacier or ice sheet | 2D | valley glaciers and ice sheets in one domain ({doc}`advanced`) |

In 2D, `mode='B'` means bed memory with **no** carving; `mode='C'` (the same as
`mode='B', carve_width=True`) carves.

## Autogenic cycling

With bed memory (modes B, C and D), ice extent and erosion can oscillate under
constant forcing: a glacier advances, retreats and advances again with no change
in climate ({doc}`../getting_started/first_1d_run` shows one). Such a run has no
single end state, so compare runs by their statistics over many cycles (the
range, mean or period of the terminus position, say), not frame by frame.

## The channel-floor datum

The tracked bed `zb` is the **channel floor** (the thalweg) of a glacier with a
parabolic cross-section. `H` is the width-**mean** ice depth, and the centreline
runs 1.5 times deeper, so every ice surface siim builds from the state is

$$z_s = z_b + 1.5\,H .$$

The physics reads only `H`: the flux closure, the sliding and erosion laws and
the driving stress all use the mean depth. The ratio is `hc_over_H` (default
1.5); `hc_over_H=1` recovers a mean-bed datum. In mode D the ratio varies per
cell, from 1.5 on valley glaciers to 1 on ice sheets, which fill their cells.

## Sub-grid glacier width

A glacier of mean thickness `H` fills a valley of width $W = \alpha_g H$
(`alpha_g`, default 5), usually wider than one grid cell. The same width enters
the ice-flux closure above, the display of ice in `landscape`, and, in modes C
and D, the **carve**: each icy cell erodes a disc of radius $\alpha_g H/2$
around it toward a parabolic trough, including terrain standing above the ice,
so a widening glacier captures neighbouring ridges and channels. The carve needs
$\alpha_g H/2$ to span more than a cell; on a coarser grid it does little and
the bed evolves much as in mode B.

## The analytical reference

`siim.analytical` solves for the steady-state profile of the same physics in
closed form. Both numerical models build it for their parameters (`m.analytical`)
and the profile plots draw it as dashed lines. It assumes an uncapped mass
balance, so treat it as a guide to the steady state's scale and shape, not the
state a run must reach. Under time-varying forcing it uses the lowest ELA and
the mean uplift rate and precipitation.

## Limits

- **Nothing is deposited.** Rivers, ice and hillslopes remove rock; the model has
  no alluvium, till, moraine, delta or basin fill, and rivers carry their load
  off the grid whatever its size (only hillslope diffusion moves rock from one
  cell to the next). `track_sediment` adds up the eroded volume passing each
  cell; it does not lay any of it down.
- **The analytical reference can be far off.** At the 1D defaults in mode A its
  divide stands at 1947 m against the run's 2565 m, mostly because it leaves out
  the cap on accumulation: with `cap_ice_accumulation=False` the run gives 2132
  m. The gap is smaller in {doc}`../getting_started/first_1d_run`.
- **Ice sheets are checked for one case only**, against the exact profile of a
  sheet that deforms without sliding. Sheets under the Coulomb and
  effective-exponent laws have no such check.
- **Sheet margins are rough.** The margin of a free-standing sheet can move back
  and forth by about 95 m under constant forcing. A margin that runs obliquely to the
  grid over a rough bed is 25 to 50 % off.
- **Mode D's cap flickers.** Where cells change class between channel and sheet,
  an ice cap's surface can move by a metre or more from one step to the next.
- **There is no calving**, and in 2D mode A ignores `bl`
  ({doc}`configuring_a_run`).
