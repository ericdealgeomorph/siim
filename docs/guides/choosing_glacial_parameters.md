# Choosing glacial parameters

Four keys set the glacial behaviour: the mass-balance gradient `beta`, the
erosion pair `ce` and `nu`, and the sliding lengths `lambda_p` (power law) and
`lambda_c` (Coulomb law). The numbers on this page come from the 1D model and
the analytical steady state at the 1D defaults (L = 50 km, U = 1 mm/yr,
β = 0.01/yr, P = 1 m/yr, z_ELA = 1500 m); the relief tables are converged
mode-A runs without the accumulation cap. Below, $c_s$ is the glacial steepness
index and $z_o$ the divide elevation.

| key | default | what to use | what it sets |
|---|---|---|---|
| `beta` | 0.01 yr⁻¹ | about 0.005 for an alpine climate; 0.001 (polar margins) to 0.01 (maritime tongues) | how fast the balance changes with elevation |
| `ce`, `nu` | 1e-5, 2 | choose the balancing sliding speed $u_b^*$ (46 m/yr at the defaults), then $c_e = U/u_b^{*\ell}$ | erosion per unit sliding speed |
| `lambda_p` | 300 m | the thickness at which you expect sliding to equal deformation | glacial relief: doubling it is worth a threefold change in `ce` |
| `lambda_c` | 1000 m | below about 300 m the basal stress is pinned at yield and the value hardly matters | the transition speed of the Coulomb law |

## The mass-balance gradient `beta`

- **For a −6.5 °C/km lapse rate and an alpine degree-day factor, β ≈ 0.005/yr
  (0.004–0.008).** The default, 0.01/yr, is a temperate maritime
  ablation-tongue value.
- **Across climates, β runs from about 0.001/yr** (continental or polar
  margins, short melt season) **to 0.01/yr** (maritime tongues, melt season
  over half the year).
- **The accumulation cap follows from β.** The balance reaches full
  accumulation $P/\beta$ above the ELA: 100 m at the defaults, 200 m at
  β = 0.005. Real balance profiles roll over to full accumulation across
  200–700 m, so the narrow default band is a symptom of the steep default β.
- **In 2D the ablation zone can take its own gradient.** Melt steepens below
  the ELA, so `beta_abl` sets $b = \beta_{\rm abl}(z - z_{\rm ELA})$ there,
  usually steeper than β; unset, β applies on both sides.

Where these come from: siim's balance is linear,
$b = \beta(z - z_{\rm ELA})$, capped at $P$. In a degree-day model with factor
DDF and lapse rate $\Gamma$,

$$\beta = \mathrm{DDF}\cdot 365\cdot|\Gamma|\cdot f_{\rm melt} \;+\; P\,\frac{d f_{\rm snow}}{dz},$$

where $f_{\rm melt}$ is the fraction of the year above freezing and the second
term, the shift of the rain/snow partition, is 5–15 % of the total near the
ELA. For Γ = −6.5 °C/km the first term is $0.014\,f_{\rm melt}$ yr⁻¹ at
DDF = 6 mm w.e. °C⁻¹ d⁻¹; degree-day factors of 3–8 are typical of the Alps
{cite:p}`hockTemperatureIndexMelt2003`. Because $f_{\rm melt}$ grows downglacier,
the real balance gradient steepens downglacier, so read `beta` as the gradient
averaged over the glacier's elevation range. Ice ablating at about twice the
snow's degree-day factor steepens it further on the tongue, toward the
0.008–0.01/yr measured on Alpine tongues.

Two worked examples (Γ = −6.5 °C/km, DDF 4 for snow and 7 for ice); the mean
annual temperature implied at the ELA checks the inputs:

| | Alps, modern | Alps, LGM |
|---|---|---|
| ELA, precipitation at the ELA, seasonal amplitude | 3000 m, 1.5–2.5 m/yr, 9 °C | 2000 m, 0.4–0.8 m/yr, 9–13 °C |
| implied mean annual T at the ELA | −5 to −4 °C | −11 to −6 °C |
| β at the ELA (yr⁻¹) | 0.0062–0.0074 | 0.0036–0.0050 |
| β over the ablation tongue (yr⁻¹) | 0.0078–0.0090 | 0.0051–0.0068 |
| rollover to full accumulation | 500–650 m | 275–355 m |
| siim `beta`, `P`, `zELA` | 0.007, 2, 3000 | 0.005, 0.6, 2000 |

Where ablation is by sublimation (the Transantarctic Mountains, say), there is
no melt-season gradient: set `zELA` below the bed so the whole domain
accumulates at `P`.

## The erosion pair `ce` and `nu`

Glacial erosion is $E_g = c_e u_b^{\ell}$ ($u_b$ in m/yr). You set the slope
exponent `nu` (ν, default 2), and siim derives ℓ from it: $\ell = 3\nu/5$
under the power law (ν = 2 gives ℓ = 1.2) and $\ell = \nu/2$ under Coulomb
(ℓ = 1). Pass `ell` to set ℓ directly.

**Choose the balancing sliding speed, not the pair.** At steady state erosion
balances uplift, so every point on the glacier slides at

$$u_b^* = (U/c_e)^{1/\ell},$$

and the steady landscape depends on $c_e$, ℓ and U only through $u_b^*$. Choose
$u_b^*$, the speed a glacier must slide to keep pace with uplift, then set
$c_e = U/u_b^{*\ell}$. The defaults give $u_b^*$ = 46.4 m/yr at U = 1 mm/yr.
A pair matched at one uplift rate drifts apart at another: doubling U steepens
the glacial reach ($c_s$) by 38 % at ν = 1.67 but by 17 % at ν = 3.33 (power
law). The divide ($z_o$) moves far less, because the ELA pins the glacial reach.

**Against observations.** The erosion rule compiled by
{cite:t}`hermanImpactGlaciersMountain2021`, $\dot e = K_g |u_s|^{\ell}$, is the
same law, so $K_g$ maps onto $c_e$. Its 106 glaciers scatter about a decade
either side of the ℓ = 1 fit (5–95 %). Values of $c_e$:

| ℓ | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|
| ν, power law | 1.67 | 2 | 2.5 | 3.33 | 4.17 | 5 |
| ν, Coulomb | 2 | 2.4 | 3 | 4 | 5 | 6 |
| $c_e$ for the default landscape | 2.2e-5 | 1.0e-5 | 3.2e-6 | 4.6e-7 | 6.8e-8 | 1.0e-8 |
| $c_e$ at the compilation's centre | 4.0e-5 | 1.5e-5 | 3.3e-6 | 2.7e-7 | 2.2e-8 | 1.8e-9 |

Only the ℓ = 1 row is centred on the data; the others extrapolate through the
point where the compilation's two fits cross (148 m/yr, 5.9 mm/yr). The default
$c_e$ = 1e-5 at ν = 2 sits 0.17 decades below the centre. One caveat is large:
the compilation's speeds are mostly surface speeds, whereas $u_b$ is sliding
alone. The default power-law glacier slides at only 20–30 % of its surface
speed (the Coulomb glacier at 90 %), so read against surface speeds the
power-law default sits 0.8–1.0 decades below the centre, at the erodible edge
of the data.

## The power-law sliding length `lambda_p`

Under the power law $u_b/u_d = (\lambda_p/H)^2$: **`lambda_p` is the ice
thickness at which sliding equals deformation**; thinner ice mostly slides,
thicker ice mostly creeps. A larger `lambda_p` makes ice slide faster at a
given stress, so the steady glacier is flatter:

| `lambda_p` (m) | 300 | 500 | 1000 | 2000 |
|---|---|---|---|---|
| glacial relief (m) | 1289 | 803 | 493 | 332 |
| sliding fraction of the flow | 0.32 | 0.58 | 0.87 | 0.97 |

Relief scales as $\lambda_p^{-0.71}$ but only as $c_e^{-0.45}$, so doubling
`lambda_p` is worth a threefold change in `ce`. The default trunk, 580 m thick
against `lambda_p` = 300 m, is deformation-dominated. At `lambda_p` ≲ 100 m the
steady state is a glacier filling the whole domain, not comparable with the
values above.

## The Coulomb sliding length `lambda_c`

`lambda_c` enters the Coulomb law only through the transition speed
$u_o = \lambda_c\,\tfrac{2A_c}{5}\tau_c^3$ (32 m/yr at the defaults), and the
steady state depends on $u_b^*/u_o$. At the Coulomb default (ν = 2, ℓ = 1,
$u_b^*$ = 100 m/yr) the basal stress is already near yield, $\tau/\tau_c$ = 0.91.

| `lambda_c` (m) | 1 | 100 | 300 | 1000 | 3000 | 10000 | 100000 |
|---|---|---|---|---|---|---|---|
| $\tau/\tau_c$ | 1.00 | 0.99 | 0.97 | 0.91 | 0.80 | 0.62 | 0.31 |
| glacial relief (m) | 807 | 798 | 789 | 750 | 678 | 565 | 351 |
| sliding fraction of the flow | 0.90 | 0.90 | 0.91 | 0.92 | 0.95 | 0.98 | 1.00 |

Up to about 300 m the stress is pinned at yield and relief barely depends on
`lambda_c`; beyond, relief falls as $\lambda_c^{-2/9}$ toward a Weertman
(cubic) law. The analytical Coulomb steady state has no `lambda_c`, so it is
right only in the pinned regime. Pinned at yield, relief is less sensitive to
`ce` (about $c_e^{-0.30}$) than under the default power law ($c_e^{-0.45}$). In
mode B `lambda_c` matters little at the defaults: the glacier cycles at every
value in the table, with a period of 280–315 kyr from 1 m to 10 km (230 kyr at
100 km).

## Fluvial parameters

The fluvial law is stream power on water discharge, $E_f = K_o Q_f^m S^n$,
with $Q_f$ in m³/yr (`Ko` = 1e-6, `m` = 0.5, `n` = 1 by default). Where no ice
lies upstream, $Q_f = P A$, so an area-based erodibility $K$ from the
literature corresponds to $K_o = K/P^m$.
