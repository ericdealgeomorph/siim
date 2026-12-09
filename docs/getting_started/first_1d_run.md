---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  name: python3
---

# Your first 1D run

The 1D model (`siim.siim1d`) evolves one long profile, from a drainage divide
at x = 0 (no flux) to an outlet held at base level (0 m) at the far end. This
run is the reference case of the siim model paper: a 60 km range under a high
ELA of 3000 m, with a shallow mass-balance gradient (`beta`) and its own
catchment shape (the Hack's-law keys `k_h`, `d` and `sigma`), on 250 m nodes. It
starts as a parabola rising from 0 m at the outlet to 1000 m at the divide,
and rock uplifts at 1 mm/yr for 20 Myr in 1 kyr steps:

```{code-cell} python
%matplotlib inline
import matplotlib.pyplot as plt
from siim.siim1d import siim as siim1d

ref = dict(L=60e3, nx=241, zELA=3000.0, beta=0.002, k_h=135.0, d=1.4,
           sigma=0.55, T=20e6, nt=20001, nt_out=1001, progress_bar=False)
m = siim1d(ref)
m.run()
```

Every other key keeps its default, including the power sliding law and mode B,
which tracks the bed and the ice thickness separately ({doc}`../guides/concepts`).

## The glacier cycles

Plot the terminus position (its distance from the divide) through time, next
to the same run in mode A, which tracks only the ice surface:

```{code-cell} python
a = siim1d(ref | {'mode': 'A'})
a.run()

fig, ax = plt.subplots(figsize=(7, 2.5), layout='constrained')
ax.plot(m.output_times / 1e6, m.Lt_out[0] / 1e3, label='mode B (default)')
ax.plot(a.output_times / 1e6, a.Lt_out[0] / 1e3, label='mode A')
ax.set(xlabel='Time (Myr)', ylabel='Terminus x (km)')
ax.legend(loc='upper left', bbox_to_anchor=(1, 1));
```

Glaciers appear after about 2 Myr, once uplift has lifted the range above the
ELA. The mode-A glacier then settles to a steady length. The mode-B glacier
never settles, although the climate is constant: it advances fast, retreats
slowly and advances again, between about 2 and 28 km, with a period of about
1.1 Myr.
This is autogenic cycling, which the bed-memory modes (B, C and D) can show;
compare such runs by their statistics over many cycles, not frame by frame.

## The long profile

Draw the last frame of the mode-A run, which has reached steady state:

```{code-cell} python
fig, axes = a.plot.profile()
```

The outlet is on the left, the divide on the right. The dashed lines are the
closed-form steady state of `siim.analytical` for the same parameters, an
approximation: here its glacier is 19.3 km long against the run's 20.5 km, and
its divide stands at 3582 m against the run's 3812 m. The arrays behind the
plot, such as `a.zb_out` (bed) and `a.H_out` (ice thickness), have shape
`(nx, n_frames)` along `a.x`.

Next: {doc}`first_2d_run`, then {doc}`../guides/configuring_a_run` to set up
your own run.
