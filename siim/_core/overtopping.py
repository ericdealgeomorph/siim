"""The overtopping-gated router surface (``overtopping_router``; modes B/C/D).

Mode C routes on the routing surface ``zb + hc*H``, so a one-cell line of ice
is shown to the router as a ridge as wide as a cell and as high as its column,
where the closure makes it ``alpha_g*H`` wide. That is right for a glacier its
valley can hold and wrong for ice that stands above its valley (a sheet, a
sheet's outlet, a piedmont tongue). This router surface lets the bed decide the
route where the valley holds the ice and the ice where it does not::

    zs_router = max(zb, (1 - phi)*A + phi*B)
    A   = zb + G_s*(hc*x)              the VALLEY form: the bed plus the column
                                       low-passed at sigma cells
    B   = G_ss*(zb + hc*x)             the SHEET form: the true surface low-passed
                                       at sigma_sheet cells (0 = unfiltered)
    phi = smoothstep(r; lo, hi)        the OVERTOPPING weight, in [0, 1]
    r   = G_s*(hc*x*x) / G_s*(x*Dv)    the thickness-weighted mean column near the
                                       cell over the thickness-weighted depth of
                                       the valley it sits in
    Dv  = closing_rc(zb) - zb          the bed's black top-hat at radius rc: how far
                                       the cell lies below its rims within rc on
                                       BOTH sides (0 on a ridge, a plane or a
                                       one-sided scarp)

``G`` is an unweighted Gaussian low-pass (truncated at
``constants.OVERTOPPING_TRUNCATE`` sigmas; looped axes wrap, the others
replicate the edge), so a column that fits inside its valley (``r <= lo``) is
routed by the bed and one that overtops it (``r >= hi``) by the ice. The
``max(zb, .)`` keeps the router's surface off the bed's underside. An outlet
guard follows (:func:`outlet_guard`).

FIREWALL (see :mod:`siim._core.driver`): the surface feeds ``cfg.route`` alone.
It is the port of the ED-307 prototype (``sheets.py`` over ``lpf.py``, its
``SH_W=top`` weight with ``SH_KAP=0``), operation for operation.
"""
import numba
import numpy as np
from scipy import ndimage as _ndi

from ..constants import OVERTOPPING_TRUNCATE


def _modes(wrap_y, wrap_x):
    """Edge modes per axis: looped axes wrap, the others replicate the edge
    (an outlet glacier is not thinned by the domain edge)."""
    return ('wrap' if wrap_y else 'nearest', 'wrap' if wrap_x else 'nearest')


def _gauss(f, sigma, wrap_y, wrap_x):
    """Unweighted Gaussian low-pass, ``sigma`` in cells (0 = identity)."""
    if sigma <= 0.0:
        return f
    return _ndi.gaussian_filter(f, sigma, mode=_modes(wrap_y, wrap_x),
                                truncate=OVERTOPPING_TRUNCATE)


@numba.njit(cache=True, parallel=True)
def _cross_extrema(src, dst, is_max, wrap_y, wrap_x):
    """One 5-point 3x3 cross dilation (``is_max=True``) or erosion (False)."""
    ny, nx = src.shape
    for y in numba.prange(ny):
        ym = y - 1 if y > 0 else (ny - 1 if wrap_y else 0)
        yp = y + 1 if y < ny - 1 else (0 if wrap_y else ny - 1)
        for x in range(nx):
            xm = x - 1 if x > 0 else (nx - 1 if wrap_x else 0)
            xp = x + 1 if x < nx - 1 else (0 if wrap_x else nx - 1)
            v0 = src[y, x]
            v1 = src[ym, x]
            v2 = src[yp, x]
            v3 = src[y, xm]
            v4 = src[y, xp]
            if is_max:
                v = v0
                if v1 > v: v = v1
                if v2 > v: v = v2
                if v3 > v: v = v3
                if v4 > v: v = v4
            else:
                v = v0
                if v1 < v: v = v1
                if v2 < v: v = v2
                if v3 < v: v = v3
                if v4 < v: v = v4
            dst[y, x] = v


@numba.njit(cache=True, inline='always')
def _vhgw_line(p, g, h, out, n, w, is_max):
    """Van Herk / Gil-Werman O(1)/sample 1-D sliding max or min of width ``w``
    over padded array ``p`` (length ``n + w - 1``) into ``out[:n]``."""
    m = n + w - 1
    # Forward prefix extrema in blocks of width w
    for start in range(0, m, w):
        end = start + w
        if end > m:
            end = m
        val = p[start]
        g[start] = val
        if is_max:
            for k in range(start + 1, end):
                pk = p[k]
                if pk > val:
                    val = pk
                g[k] = val
        else:
            for k in range(start + 1, end):
                pk = p[k]
                if pk < val:
                    val = pk
                g[k] = val
        # Backward suffix extrema in the same block
        val = p[end - 1]
        h[end - 1] = val
        if is_max:
            for k in range(end - 2, start - 1, -1):
                pk = p[k]
                if pk > val:
                    val = pk
                h[k] = val
        else:
            for k in range(end - 2, start - 1, -1):
                pk = p[k]
                if pk < val:
                    val = pk
                h[k] = val
    if is_max:
        for i in range(n):
            a = h[i]
            b = g[i + w - 1]
            out[i] = a if a >= b else b
    else:
        for i in range(n):
            a = h[i]
            b = g[i + w - 1]
            out[i] = a if a <= b else b


@numba.njit(cache=True, parallel=True)
def _box_extrema_2d(src, rad, is_max, wrap_y, wrap_x, tmp, dst):
    """Separable ``(2*rad + 1)`` square dilation or erosion via parallel
    Van Herk / Gil-Werman 1-D passes (bit-for-bit identical to
    ``scipy.ndimage.maximum_filter1d`` / ``minimum_filter1d``)."""
    ny, nx = src.shape
    w = 2 * rad + 1
    # Pass 1: axis 0 (columns in parallel)
    my = ny + 2 * rad
    for x in numba.prange(nx):
        p = np.empty(my)
        g = np.empty(my)
        h = np.empty(my)
        out = np.empty(ny)
        for k in range(my):
            yy = k - rad
            if yy < 0:
                yy = yy % ny if wrap_y else 0
            elif yy >= ny:
                yy = yy % ny if wrap_y else ny - 1
            p[k] = src[yy, x]
        _vhgw_line(p, g, h, out, ny, w, is_max)
        for y in range(ny):
            tmp[y, x] = out[y]
    # Pass 2: axis 1 (rows in parallel)
    mx = nx + 2 * rad
    for y in numba.prange(ny):
        p = np.empty(mx)
        g = np.empty(mx)
        h = np.empty(mx)
        out = np.empty(nx)
        for k in range(mx):
            xx = k - rad
            if xx < 0:
                xx = xx % nx if wrap_x else 0
            elif xx >= nx:
                xx = xx % nx if wrap_x else nx - 1
            p[k] = tmp[y, xx]
        _vhgw_line(p, g, h, out, nx, w, is_max)
        for x in range(nx):
            dst[y, x] = out[x]


def valley_depth(zb, radius_cells, wrap_y, wrap_x):
    """``Dv = closing(zb) - zb >= 0``: the grey closing of the bed by an octagon
    of ``radius_cells`` cells, ``radius_cells`` steps that alternate a 3x3 cross
    (the larger of the two 1-D filters) and a 3x3 square, each axis with its own
    edge mode (looped axes wrap, the others replicate the edge). Max (min)
    filters commute, so each half runs its crosses and then its squares as one
    square of side ``2*n_square + 1``, the same values as the alternating steps;
    the squares are O(1) a cell at any radius (:func:`_box_extrema_2d`). For a
    finite float64 ``zb`` it equals the ``scipy.ndimage`` min/max filter
    construction it replaced bit for bit."""
    n_cross, n_square = (radius_cells + 1) // 2, radius_cells // 2
    wy, wx = bool(wrap_y), bool(wrap_x)
    cur = np.array(zb, dtype=np.float64, copy=True, order='C')
    buf = np.empty_like(cur)
    tmp = np.empty_like(cur)
    for is_max in (True, False):
        for _ in range(n_cross):
            _cross_extrema(cur, buf, is_max, wy, wx)
            cur, buf = buf, cur
        if n_square:
            _box_extrema_2d(cur, n_square, is_max, wy, wx, tmp, buf)
            cur, buf = buf, cur
    return np.maximum(cur, zb) - zb


def outlet_guard(zr, zs_true, x, border, wrap_y, wrap_x):
    """Show an icy base-level border cell at its true surface where no interior
    neighbour's true surface stands above it. A border cell's thickness copies
    its dominant donor's, so where the border's bed stands above the donor's the
    donor ponds and a router that does not see the column keeps sending the ice
    there; nothing can reach such a cell downhill on the true surface."""
    if not (border & (x > 0.0)).any():
        return zr
    inner = np.where(border, -np.inf, zs_true)
    nmax = _ndi.maximum_filter(inner, size=3, mode=_modes(wrap_y, wrap_x))
    wall = border & (x > 0.0) & (zs_true >= nmax)
    return np.where(wall, np.maximum(zr, zs_true), zr) if wall.any() else zr


def router_surface(zb, zs_true, hc, x, dv, sigma, sigma_sheet, band, wrap_y,
                   wrap_x, border):
    """The overtopping-gated router surface (module docstring). ``zb`` the
    post-uplift bed, ``zs_true`` the true surface ``zb + hc*x`` (the driver's
    routing surface), ``hc`` the datum (scalar, or mode D's per-cell field),
    ``x`` the lagged thickness iterate, ``dv`` :func:`valley_depth` of ``zb``,
    ``sigma``/``sigma_sheet`` the two low-pass lengths in cells, ``band`` the
    gate ``(lo, hi)`` on ``r``, ``border`` the base-level border mask."""
    lo, hi = band
    col = hc * x
    g = lambda f: _gauss(f, sigma, wrap_y, wrap_x)
    gx = g(x)                                  # the low-passed thickness
    ok = gx > 1e-9
    den = np.where(ok, gx, 1.0)
    D = np.where(ok, g(x * dv) / den, 0.0)
    hcX = np.where(ok, g(col * x) / den, 0.0)
    r = np.where(ok, hcX / np.maximum(D, 1e-6), 0.0)
    t = np.clip((r - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    phi = t * t * (3.0 - 2.0 * t)
    A = zb + g(col)
    if sigma_sheet > 0.0:
        z0 = float(zb.min())                   # low-pass relief, not elevation
        B = z0 + _gauss(zb - z0 + col, sigma_sheet, wrap_y, wrap_x)
    else:
        B = zs_true
    zr = np.maximum(zb, A + phi * (B - A))
    return outlet_guard(zr, zs_true, x, border, wrap_y, wrap_x)
