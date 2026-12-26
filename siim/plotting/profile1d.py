"""The 1D model's ``siim_plotter`` (``m.plot``): profiles, movies and the private
limit-cycle and phase-portrait helpers. ``siim.siim1d`` imports it from here.
"""
import warnings

import numpy as np

from .._output import output_path
from ._profiles import (ProfileMethods, PROFILE_FIELDS, profile_data,
                        draw_panel, field_limits)
from ._style import COLORS, style_axes


class siim_plotter(ProfileMethods):
    """Handles all visualization for the siim model.
    Accesses model state via self.model reference."""

    def __init__(self, model):
        self.model = model

    _PROFILE_XLABEL = 'x (km)'      # the 1D grid coordinate, not a channel distance

    def analytical(self, ax=None, bistable=True, basin_rank=0, ref=-1, *legacy,
                   plot_analytical=None, alpha_ice=None, alpha_zb=None):
        """Plot the analytical SS profile alone, drawn as ``profile`` draws
        it (the same renderer, figure, orientation and colours). Handles all
        flags 1–5; for the bistable flags (4, 5), the fluvial alternative is
        dotted when ``bistable=True``. ``basin_rank`` and ``ref`` are accepted
        for call compatibility with the 2D plotter and have no effect.
        Returns the Axes, or None when there is no steady state to draw.

        ``plot_analytical``, ``alpha_ice`` and ``alpha_zb`` are deprecated and
        will be removed in 1.0. So is the pre-0.10 positional order
        ``(ax, alpha_ice, alpha_zb, plot_analytical, bistable)``: a non-bool
        second argument (or a fifth) is read that way, with a warning.
        """
        if legacy or not isinstance(bistable, (bool, np.bool_)):
            if len(legacy) > 1:
                raise TypeError('analytical() takes at most 5 positional arguments')
            warnings.warn('analytical(ax, alpha_ice, alpha_zb, plot_analytical, '
                          'bistable) positional arguments are deprecated and will be '
                          'removed in 1.0; pass bistable= by keyword',
                          DeprecationWarning, stacklevel=2)
            if isinstance(ref, (bool, np.bool_)) and not ref:
                return None                           # the old plot_analytical=False
            bistable = bool(legacy[0]) if legacy else True
        ignored = 'it is ignored: the fills follow profile()'
        for name, value, advice in (
                ('plot_analytical', plot_analytical, 'skip the call instead of passing False'),
                ('alpha_ice', alpha_ice, ignored), ('alpha_zb', alpha_zb, ignored)):
            if value is not None:
                warnings.warn(f'analytical({name}=) is deprecated and will be removed '
                              f'in 1.0; {advice}', DeprecationWarning, stacklevel=2)
        if plot_analytical is not None and not plot_analytical:
            return None
        m = self.model
        reference = self._analytical_overlay(bistable)
        if reference is None:
            print('No analytical solution available for the current model setup.')
            return None
        if m.analytical.glacier_flag == -1:
            return None
        return self._draw_analytical(ax, reference)

    def _water_display_1d(self, i):
        """Reconstruct the water DISPLAY layer for output frame ``i`` (the
        elevation panel's ponds + sea).

        Water is not stored state — ``z_out`` is the TRUE bed+ice surface
        (true-state output convention). This mirrors the model's erosion
        working view: an ICE-FREE base-level outlet presents the WATER LINE
        ``max(zs, bl)`` (its Dirichlet datum, so the MINIMUM waterline is
        ``bl`` — 0 by default — NOT the outlet's own bed sill), then
        :meth:`lake_fill_1d` propagates that level up over any submerged
        trough. An icy (outflow) outlet keeps its true surface (no floor).

        Returns ``(zs_true, z_fill, wet)``: the true presented surface, the
        lake-filled water surface, and the boolean wet mask
        (``z_fill > zs_true``). The caller paints ``zs_true..z_fill`` on the wet
        segments (skipping ice-dammed ones). ``lake_fill_1d`` walks the run's
        FINAL divide indices, so snapshots near a divide migration flood
        approximately."""
        m = self.model
        zs_true = m.zb_out[:, i] + m.hc_over_H * m.H_out[:, i]
        ice = m.H_out[:, i] > 0.0
        bl_i = m.bl_run[m.output_steps[i]]
        z_water = m.z_out[:, i].copy()
        if m.didx_l >= 0 and not ice[0]:
            z_water[0] = max(z_water[0], bl_i)
        if m.didx_r < m.nx and not ice[m.nx - 1]:
            z_water[m.nx - 1] = max(z_water[m.nx - 1], bl_i)
        z_fill = m.lake_fill_1d(z_water)
        wet = z_fill > zs_true + 1e-2
        return zs_true, z_fill, wet

    _PROFILE_FIELDS = tuple(PROFILE_FIELDS)
    _PROFILE_MOVIE = 'profile_1d'

    def _profile_source(self, ref=-1, basin_rank=0):
        m = self.model
        if not hasattr(m, 'z_out') or not m.z_out.size:
            raise ValueError('No simulation output; run the model first.')
        values = {spec.attribute: np.asarray(getattr(m, spec.attribute + '_out')).T
                  for spec in PROFILE_FIELDS.values()}
        return profile_data(
            **values, zb=m.zb_out.T, x=m.x / 1e3, times=m.output_times,
            ela=m.zELA_out, uplift=m.U_matrix[:, m.output_steps].T,
            water_level=m.bl_run[m.output_steps],
            tau_c=m.tau_c if m.sliding_law in ('coulomb', 'scale-coulomb') else None, context='',
        )

    def _analytical_overlay(self, bistable):
        m = self.model
        if m.analytical is None:                  # the run has no steady state
            return None
        surface, bed = m.analytical._analytical_profiles()
        if surface is None or bed is None:
            return None
        # On the analytical's own grid: the model forwards nx, L and xo, so it
        # is m.x unless the reference was re-solved on another grid.
        return profile_data(
            x=m.analytical.x / 1e3, surface=surface, bed=bed, ela=m.zELA,
            surface_alt=(m.analytical.surface_alt
                         if bistable and m.analytical.glacier_flag in (4, 5) else None),
            H=m.analytical._analytical_ice_thickness(),
            Qg=m.analytical._analytical_ice_flux(),
            Qf=m.analytical._analytical_water_flux(),
        )

    def _draw_profile_extra(self, ax, data, i, field):
        if field != 'elevation':
            return
        m = self.model
        x_km = data.x
        ice = data.H[i] > 0
        zs_true, z_fill, wet = self._water_display_1d(i)
        if wet.any():
            hw = 0.5 * abs(x_km[1] - x_km[0])
            labeled = False
            w = np.flatnonzero(wet)
            seg_starts = w[np.r_[True, np.diff(w) > 1]]
            seg_ends = w[np.r_[np.diff(w) > 1, True]]
            for a, b in zip(seg_starts, seg_ends):
                # downstream (toward-outlet) dam cell; skip ice-dammed
                dam = a - 1 if b <= m.didx_l else (b + 1 if a >= m.didx_r else -1)
                if 0 <= dam < self.model.nx and ice[dam]:
                    continue
                lbl = None if labeled else "Water"
                if b > a:
                    ax.fill_between(x_km[a:b+1], zs_true[a:b+1],
                                    z_fill[a:b+1], color=COLORS["water"],
                                    alpha=0.5, label=lbl)
                else:   # single-cell pond: explicit half-cell rectangle
                    ax.fill_between([x_km[a] - hw, x_km[a] + hw],
                                    [zs_true[a], zs_true[a]],
                                    [z_fill[a], z_fill[a]],
                                    color=COLORS["water"], alpha=0.5, label=lbl)
                labeled = True

    def _draw_field(self, ax, i, field='elevation', analytical=True,
                    bistable=True, legend=True):
        """Single-panel adapter used by the limit-cycle plots."""
        data = self._profile_source()
        reference = self._analytical_overlay(bistable) if analytical else None
        draw_panel(ax, field, data, i, reference)
        self._draw_profile_extra(ax, data, i, field)
        ax.set_xlabel(self._PROFILE_XLABEL)
        style_axes(ax, legend=legend)

    def _pick_side(self, side=None):
        """Terminus side to analyse: the given index, or (None) the side with
        the largest terminus excursion. Ignores all-NaN (ice-free) sides."""
        if side is not None:
            return int(side)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            spreads = (np.nanmax(self.model.Lt_out, axis=1)
                       - np.nanmin(self.model.Lt_out, axis=1))
        return int(np.nanargmax(spreads)) if np.isfinite(spreads).any() else 0

    def _detect_limit_cycle(self, side=None, n_settle=None, prominence_frac=0.15):
        """Locate the settled limit cycle in the terminus-position series Lt(t).

        Returns a dict with the chosen ``side``, the (t, Lt) series, the
        detected terminus maxima, the last full cycle window ``(i0, i1)``
        bounded by the two most-settled successive maxima, the ``period``, and
        the peak-to-peak ``amplitude``. The *last* cycle is used because the
        MISI oscillation takes a few cycles to settle into a consistent period.
        """
        from scipy.signal import find_peaks
        m = self.model
        if not hasattr(m, "Lt_out") or m.Lt_out.size == 0:
            raise ValueError("No simulation output available; run the model first.")
        t = m.output_times
        side = self._pick_side(side)
        Lt = m.Lt_out[side].astype(float)
        valid = np.isfinite(Lt)
        if valid.sum() < 3:
            raise ValueError(f"Side {side} is glaciated for too few frames to find a cycle.")
        # interpolate over ice-free (NaN) gaps so peak-finding stays continuous.
        Lt_f = Lt.copy()
        if not valid.all():
            Lt_f[~valid] = np.interp(np.flatnonzero(~valid),
                                     np.flatnonzero(valid), Lt[valid])
        amp = float(np.nanmax(Lt_f) - np.nanmin(Lt_f))
        if amp <= 0:
            raise ValueError("Terminus position is constant — no limit cycle to identify.")
        # skip the leading transient; default to the second half of the run.
        if n_settle is None:
            n_settle = Lt_f.size // 2
        peaks, _ = find_peaks(Lt_f, prominence=prominence_frac * amp)
        settled = peaks[peaks >= n_settle]
        use = settled if settled.size >= 2 else peaks
        if use.size < 2:
            raise ValueError(
                "Could not identify two successive terminus maxima — the run may not "
                "contain a full settled cycle yet, or try lowering prominence_frac.")
        i0, i1 = int(use[-2]), int(use[-1])  # last (most settled) full cycle
        return dict(side=side, t=t, Lt=Lt, Lt_filled=Lt_f, peaks=peaks,
                    settled_peaks=use, i0=i0, i1=i1,
                    period=float(t[i1] - t[i0]), amplitude=amp, n_settle=n_settle)

    def _cycle_field_ylim(self, field, sample_idx, z_max=None):
        """Use the shared unit/limit policy for the selected cycle snapshots."""
        data = self._profile_source()
        arrays = [getattr(data, PROFILE_FIELDS[field].attribute)[sample_idx]]
        if field == 'elevation':
            arrays.extend([data.zb[sample_idx], data.ela[sample_idx],
                           data.water_level[sample_idx]])
        elif field == 'erosion_rate':
            arrays.append(data.uplift[sample_idx])
        elif field == 'shear_stress':
            arrays.append(data.tau_c)
        lo, hi = field_limits(field, *arrays)
        return lo, z_max if field == 'elevation' and z_max is not None else hi

    def _limit_cycle(self, side=None, n=10, field="elevation", n_settle=None,
                    prominence_frac=0.15, figsize=None, ncols=5, z_max=None,
                    analytical=None, bistable=True, mark_lt=True, legend=False,
                    save=False, path="limit_cycle", run_id=None):
        """Private research plot of the terminus-position limit cycle.

        Top panel: terminus position ``Lt`` vs time, with detected maxima
        marked and the last (most settled) full cycle shaded. Below: a grid of
        ``n`` snapshots of ``field`` evenly spaced across that one cycle, from
        its starting maximum (most-advanced terminus) through to the next.

        Parameters
        ----------
        side : int or None
            Terminus side (0/1) to analyse. None auto-selects the side with the
            largest terminus excursion.
        n : int
            Number of snapshot panels spanning one cycle (default 10).
        field : str
            One field drawn in every snapshot panel (default 'elevation'). Any
            field ``plot`` supports: 'elevation', 'ice_thickness', 'ice_flux',
            'water_flux', 'erosion_rate' (log-scaled, with the uplift rate as a
            black dashed line), 'shear_stress', 'sliding_velocity'. All panels
            share a y-limit computed across the cycle so frames are comparable.
        n_settle : int or None
            Number of leading output frames to treat as transient and exclude
            from cycle detection. None uses the second half of the run.
        prominence_frac : float
            Maxima-detection prominence as a fraction of the Lt peak-to-peak
            amplitude (default 0.15).
        ncols : int
            Columns in the snapshot grid (default 5).
        mark_lt : bool
            Draw the terminus position Lt as a thin dashed vertical line on each
            snapshot panel (default True; skipped on ice-free frames).
        analytical : bool or None
            Overlay the analytical SS solution on each snapshot. None defaults
            to True for the 'eff-exp' sliding law only; ``bistable``
            additionally overlays the fluvial alt SS in regimes with flags 4, 5.
        save : bool
            If True, save a PNG via output_path ({run_id}_limit_cycle or path).

        Returns
        -------
        (fig, info) : the Figure and the detection dict (side, period,
            amplitude, cycle window, ...) from ``_detect_limit_cycle``.
        """
        import matplotlib.gridspec as gridspec
        import matplotlib.pyplot as plt
        m = self.model
        if analytical is None:  # default on for eff-exp only
            analytical = (m.sliding_law == 'eff-exp')
        info = self._detect_limit_cycle(side=side, n_settle=n_settle,
                                        prominence_frac=prominence_frac)
        i0, i1, t, Lt = info["i0"], info["i1"], info["t"], info["Lt"]
        # n snapshot indices evenly spaced across the cycle [i0, i1].
        sample_idx = np.unique(np.round(np.linspace(i0, i1, n)).astype(int))
        nrows = int(np.ceil(sample_idx.size / ncols))
        if figsize is None:
            figsize = (3.2 * ncols, 2.6 * (nrows + 1))
        fig = plt.figure(figsize=figsize, facecolor="white")
        gs = gridspec.GridSpec(nrows + 1, ncols, figure=fig)

        # --- top panel: terminus position vs time ---
        ax_t = fig.add_subplot(gs[0, :])
        ax_t.plot(t / 1e3, Lt / 1e3, color="navy", lw=1)
        ax_t.plot(t[info["peaks"]] / 1e3, Lt[info["peaks"]] / 1e3, "v",
                  color="darkorange", ms=6, label="terminus maxima")
        ax_t.axvspan(t[i0] / 1e3, t[i1] / 1e3, color="goldenrod", alpha=0.15,
                     label="cycle shown")
        ax_t.plot(t[sample_idx] / 1e3, Lt[sample_idx] / 1e3, "o", color="crimson",
                  ms=4, label="snapshots")
        ax_t.set_xlabel("Time (kyr)")
        ax_t.set_ylabel("Terminus $L_t$ (km)")
        ax_t.set_title(
            f"Limit cycle: side {info['side']}, period = {info['period'] / 1e3:.2f} kyr, "
            f"amplitude = {info['amplitude'] / 1e3:.2f} km")
        ax_t.legend(loc="best")
        ax_t.grid(True, alpha=0.2)

        # --- snapshot grid spanning one cycle, max Lt -> next max Lt ---
        x_km = m.x / 1e3
        ylim = self._cycle_field_ylim(field, sample_idx, z_max)
        for k, idx in enumerate(sample_idx):
            r, c = divmod(k, ncols)
            ax = fig.add_subplot(gs[r + 1, c])
            self._draw_field(ax, int(idx), field=field, analytical=analytical,
                             bistable=bistable, legend=(legend and k == 0))
            ax.set_xlim(x_km[0], x_km[-1])
            if ylim is not None:
                ax.set_ylim(*ylim)
            if mark_lt and np.isfinite(Lt[idx]):  # terminus position reference
                ax.axvline(Lt[idx] / 1e3, color="dimgray", ls="--", lw=0.8,
                           zorder=5, label="$L_t$")
                if legend and k == 0:
                    ax.legend(loc="upper left")
            ax.set_title(f"t = {t[idx] / 1e3:.1f} kyr")
            if c != 0:
                ax.set_ylabel("")
            if r + 1 != nrows:
                ax.set_xlabel("")
        fig.tight_layout()

        if save:
            fname = f"{run_id}_limit_cycle" if run_id else path
            fig.savefig(output_path(fname, "images") + ".png", dpi=150,
                        bbox_inches="tight")
        return fig, info

    @staticmethod
    def _x_ela_crossing(x, z, ela, ice, Lt_ref=np.nan):
        """Position where surface ``z`` crosses ``ela`` within ice (the
        snowline), or NaN if there is no crossing. When several exist, the one
        nearest ``Lt_ref`` is returned, isolating the active flank's snowline."""
        d = z - ela
        cross = np.flatnonzero((d[:-1] * d[1:] < 0) & ice[:-1] & ice[1:])
        if cross.size == 0:
            return np.nan
        xc = x[cross] + (x[cross + 1] - x[cross]) * (
            -d[cross] / (d[cross + 1] - d[cross]))
        if np.isfinite(Lt_ref):
            return float(xc[np.argmin(np.abs(xc - Lt_ref))])
        return float(xc[0])

    def _x_ela_at(self, k, Lt_k):
        """Snowline position at output frame ``k`` (ice surface ∩ ELA),
        restricted to glaciated nodes (H > 0), using the per-frame ELA."""
        m = self.model
        return self._x_ela_crossing(m.x, m.z_out[:, k], m.zELA_out[k],
                                    m.H_out[:, k] > 0, Lt_k)

    def _analytical_phase_ss(self):
        """Steady-state phase coordinates from the analytical solution:
        dict(lt=terminus x, xela=snowline x, bed=mean bed / ELA), or None if
        there is no glacial SS."""
        import warnings
        a = self.model.analytical
        if a is None:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a_surf, a_bed = a._analytical_profiles()
        if (a_surf is None or a_bed is None
                or a.glacier_flag not in (2, 3, 4, 5) or not np.isfinite(a.Lt)):
            return None
        lt = a.Lt - a.head                        # on a.x, from the divide node
        xela = self._x_ela_crossing(a.x, a_surf, a.zELA, (a_surf - a_bed) > 0, lt)
        return dict(lt=lt, xela=xela, bed=float(a_bed.mean()) / a.zELA)

    # phase-portrait axis modes -> (label, can-be-negative)
    _PHASE_AXES = {
        "length": (r"Normalized glacier length, $L_t / L$", False),
        "ela": (r"Normalized ELA position, $x_{\mathrm{ELA}} / L$", False),
        "imbalance": (r"Domain-mean imbalance, $\langle \dot{E} - U \rangle$ (m/yr)", True),
        "bed": (r"Normalized mean bed, $\langle z_b \rangle / z_{\mathrm{ELA}}$", True),
    }

    def _limit_cycle_phase(self, side=None, xaxis="length", yaxis="imbalance",
                          ax=None, figsize=(7, 6), cmap="viridis", lw=1.5,
                          alpha=0.8, n_settle=0, logx=False, analytical=True,
                          colorbar=True, save=False, path="limit_cycle_phase",
                          run_id=None):
        """Private research phase portrait of the terminus limit cycle.

        Plots the glacier's trajectory through state space over the whole run,
        colored by time. The ``xaxis``/``yaxis`` quantities are each one of::

          'length'    : normalized glacier length, L_t / L
          'ela'       : normalized ELA position x_ELA / L, where x_ELA is the
                        point at which the ice surface z crosses the ELA
          'imbalance' : domain-mean erosion–uplift imbalance <E - U> (m/yr),
                        which is 0 at steady state
          'bed'       : domain-mean bedrock elevation normalized by the ELA,
                        <z_b> / z_ELA

        Default axes are x='length', y='imbalance'. The transient spirals in
        toward the closed limit-cycle loop; frames with no terminus or no
        surface/ELA crossing break the line.

        Parameters
        ----------
        side : int or None
            Terminus side; None auto-selects the most active side.
        xaxis, yaxis : {'length', 'ela', 'imbalance', 'bed'}
            State variables for the two axes (see above).
        n_settle : int
            Leading output frames to drop as transient (default 0 = whole run).
        logx : bool
            Log-scale the x axis (default False).
        analytical : bool
            Overlay the analytical steady state as a point, default True (the
            'imbalance' coordinate of the SS is 0 by definition). Skipped when
            the analytical has no glacial SS (glacier_flag not in 2–5).
        colorbar : bool
            Draw the time colorbar (default True).

        Returns
        -------
        (fig, data) : the Figure and a dict with the side, time ``t``, the phase
            coordinates ``x``/``y``, the ``xaxis``/``yaxis`` modes, and the
            analytical ``ss_point`` (x_ss, y_ss).
        """
        from matplotlib.collections import LineCollection
        import matplotlib.pyplot as plt
        m = self.model
        if not hasattr(m, "Lt_out") or m.Lt_out.size == 0:
            raise ValueError("No simulation output available; run the model first.")
        for axname in (xaxis, yaxis):
            if axname not in self._PHASE_AXES:
                raise ValueError(f"axis must be one of {sorted(self._PHASE_AXES)}")
        side = self._pick_side(side)
        sl = slice(int(n_settle), None)
        t = m.output_times[sl]
        Lt = m.Lt_out[side][sl].astype(float)
        frames = np.arange(m.output_times.size)[sl]

        # per-frame candidate coordinate series
        x_ela = np.array([self._x_ela_at(int(frames[j]), Lt[j])
                          for j in range(t.size)])
        imbalance = (m.erosion_rate_out[:, frames]
                     - m.U_matrix[:, m.output_steps[frames]]).mean(axis=0)
        bed = m.zb_out[:, frames].mean(axis=0) / m.zELA_out[frames]
        a_ss = (self._analytical_phase_ss()
                if (analytical and hasattr(m, "analytical")) else None)
        series = {
            "length": (Lt / m.L, (a_ss["lt"] / m.L) if a_ss else np.nan),
            "ela": (x_ela / m.L, (a_ss["xela"] / m.L) if a_ss else np.nan),
            "imbalance": (imbalance, 0.0 if a_ss else np.nan),
            "bed": (bed, a_ss["bed"] if a_ss else np.nan),
        }
        x, x_ss = series[xaxis]
        y, y_ss = series[yaxis]

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, facecolor="white")
        else:
            fig = ax.figure

        # time-colored trajectory (segments with a NaN endpoint don't render).
        pts = np.column_stack([x, y]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        norm = plt.Normalize(t[0] / 1e3, t[-1] / 1e3)
        lc = LineCollection(segs, cmap=cmap, norm=norm)
        lc.set_array(t[:-1] / 1e3)
        lc.set_linewidth(lw)
        lc.set_alpha(alpha)
        ax.add_collection(lc)

        # balance reference line on whichever axis is the imbalance.
        bal = r"$\langle \dot{E} - U \rangle = 0$"
        if xaxis == "imbalance":
            ax.axvline(0.0, color="dimgray", ls="--", lw=0.8, label=bal)
        if yaxis == "imbalance":
            ax.axhline(0.0, color="dimgray", ls="--", lw=0.8, label=bal)

        if np.isfinite(x_ss) and np.isfinite(y_ss):
            ax.plot(x_ss, y_ss, "*", color="crimson", ms=15, mec="black",
                    mew=0.6, zorder=6, label="analytical SS")

        finite = np.isfinite(x) & np.isfinite(y)
        if finite.any():
            k0 = int(np.flatnonzero(finite)[0])
            ax.plot(x[k0], y[k0], "o", color="black", ms=5, label="start")
            xs = np.append(x[finite], x_ss)  # include SS point in the view
            ys = np.append(y[finite], y_ss)
            xmin, xmax = np.nanmin(xs), np.nanmax(xs)
            ymin, ymax = np.nanmin(ys), np.nanmax(ys)
            xpad = 0.05 * (xmax - xmin) if xmax > xmin else 0.05
            ypad = 0.05 * (ymax - ymin) if ymax > ymin else 0.05
            # clamp at 0 only for non-negative coordinates.
            xlo = xmin - xpad if self._PHASE_AXES[xaxis][1] else max(0.0, xmin - xpad)
            ylo = ymin - ypad if self._PHASE_AXES[yaxis][1] else max(0.0, ymin - ypad)
            ax.set_xlim(xlo, xmax + xpad)
            ax.set_ylim(ylo, ymax + ypad)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(self._PHASE_AXES[xaxis][0])
        ax.set_ylabel(self._PHASE_AXES[yaxis][0])
        ax.set_title(f"Limit-cycle phase portrait (side {side})")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.2)
        if colorbar:
            fig.colorbar(lc, ax=ax, label="Time (kyr)")
        fig.tight_layout()

        if save:
            fname = f"{run_id}_limit_cycle_phase" if run_id else path
            fig.savefig(output_path(fname, "images") + ".png", dpi=150,
                        bbox_inches="tight")
        return fig, dict(side=side, t=t, x=x, y=y, xaxis=xaxis, yaxis=yaxis,
                         ss_point=(x_ss, y_ss))
