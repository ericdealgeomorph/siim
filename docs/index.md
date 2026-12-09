# siim — Sliding Ice Incision Model

siim is a landscape evolution model in which glaciers and rivers erode the same
bedrock. Rivers incise by stream power. Glaciers erode at a rate set by their
sliding speed; their ice discharge is the mass balance accumulated down the
flow network, like runoff, and their thickness follows from that discharge and
the surface slope through a sliding law. As the equilibrium-line altitude (ELA)
moves, one model grows a range, carves glacial troughs and overdeepenings, and
lets rivers rework them.

Three front ends share one set of physics and defaults (`siim.constants`):

- **1D profile model** (`siim.siim1d`): one glacial–fluvial long profile; a run
  takes seconds.
- **2D landscape model** (`siim.siim2d`): a raster landscape with flow routing,
  sub-grid glacier width, hillslope diffusion and optional flexure.
  `siim.escarpment` adds a rifted-margin variant.
- **Analytical steady state** (`siim.analytical`): closed-form steady-state
  profiles, and a regime map of the steady state across the ELA and the ratio
  of glacial to fluvial erosion; both numerical models draw it as a reference.

![A 2D run after 500 kyr: an ice cap over a ridge, with outlet glaciers in valleys draining to both sides.](figures/first_2d_run_landscape.png)

Start with {doc}`getting_started/install`, then
{doc}`getting_started/first_1d_run`. fastscape users can also plug siim's
glacial processes into their own xsimlab models
({doc}`guides/fastscape_processes`).

A paper describing the model is in preparation. Until then, cite the software
through the repository's `CITATION.cff`.

```{toctree}
:maxdepth: 2
:caption: Get started

getting_started/install
getting_started/first_1d_run
getting_started/first_2d_run
```

```{toctree}
:maxdepth: 2
:caption: Guides

guides/concepts
guides/configuring_a_run
guides/choosing_glacial_parameters
guides/outputs_and_io
guides/parameter_reference
guides/advanced
guides/fastscape_processes
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/index
```

```{toctree}
:maxdepth: 1
:caption: Bibliography

references
```
