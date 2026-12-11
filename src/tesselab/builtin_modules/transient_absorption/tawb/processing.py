"""Non-destructive processing. A pipeline is a list of step dicts:
{"type": str, "enabled": bool, "params": {...}}. The raw data is never modified;
the processed data is always recomputed from raw.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .io import Dataset

STEP_LABELS = {
    "wavecal": "Wavelength calibration",
    "background": "Background subtraction",
    "solvent": "Solvent subtraction",
    "spectral_crop": "Spectral range",
    "mask": "Remove region",
    "chirp": "Chirp correction",
    "time_shift": "Time-zero shift",
    "delay_crop": "Delay range",
    "bin": "Spectral binning",
    "smooth": "Spectral smoothing",
    "scale": "Scale",
    "remove_delays": "Remove delays",
    "time_scale": "Rescale delay axis",
    "smooth_time": "Smooth along delay",
    "bin_time": "Bin delays",
    "normalize": "Normalise",
    "spec_units": "Spectral axis units",
    "signal_units": "Signal units",
    "rebaseline": "Baseline from signal-free regions",
}
NORM_MODES = {"traces_max": "each kinetic trace to its maximum", "traces_min": "each kinetic trace to its minimum",
              "traces_at": "each kinetic trace to its value at a chosen delay",
              "spectra_max": "each spectrum to its maximum", "spectra_min": "each spectrum to its minimum",
              "spectra_at": "each spectrum to its value at a chosen wavelength",
              "global_max": "the whole dataset to its maximum", "global_min": "the whole dataset to its minimum"}
# recommended order when a new step is inserted
ORDER = ["wavecal", "time_scale", "background", "solvent", "spectral_crop", "mask", "chirp", "time_shift", "delay_crop",
         "remove_delays", "bin", "bin_time", "smooth", "smooth_time", "scale", "normalize", "signal_units", "spec_units",
         "rebaseline"]


def make_step(kind: str, **params) -> dict:
    return {"type": kind, "enabled": True, "params": params}


def describe(step: dict, unit: str = "nm") -> str:
    p, k = step["params"], step["type"]
    u = "cm⁻¹" if unit == "cm-1" else "nm"
    if k == "background":
        return f"Background: mean of delays ≤ {p['before']:g} ps"
    if k == "solvent":
        return f"Solvent: “{p.get('name', '?')}” × {p['scale']:.3g}, shifted {p['shift']:+.3g} ps"
    if k == "spectral_crop":
        return f"Spectral range {p['wmin']:g}–{p['wmax']:g} {u}"
    if k == "mask":
        r = f" ({p['reason']})" if p.get("reason") else ""
        return f"Remove {p['lo']:g}–{p['hi']:g} {u}{r}"
    if k == "chirp":
        curve = ("given coefficients" if p.get("coeffs") else
                 f"order {p.get('order', 2)} polynomial through {len(p.get('points', []))} points")
        return f"Chirp: {curve}; source {p.get('source', 'unspecified')}" + (f" ({p['reference']})" if p.get("reference") else "")
    if k == "time_shift":
        return f"Time zero shifted by {p['dt']:+.3g} ps"
    if k == "delay_crop":
        return f"Delays {p['tmin']:g} to {p['tmax']:g} ps"
    if k == "bin":
        return f"Bin every {p['n']} spectral points"
    if k == "smooth":
        return f"Smooth over {p['window']} spectral points"
    if k == "scale":
        return f"Multiply by {p['factor']:g}"
    if k == "wavecal":
        return f"Wavelength = {p['offset']:.4g} nm + {p['slope']:.5g} nm × pixel"
    if k == "remove_delays":
        return f"Remove delays {p['tmin']:g} to {p['tmax']:g} ps"
    if k == "time_scale":
        return f"Delays multiplied by {p['factor']:g}"
    if k == "smooth_time":
        return f"Smooth over ±{int(p['n'])} delays"
    if k == "bin_time":
        return f"Bin every {int(p['n'])} delays"
    if k == "normalize":
        extra = f" ({p['at']:g})" if p["mode"] in ("traces_at", "spectra_at") else ""
        return f"Normalise {NORM_MODES[p['mode']]}{extra}"
    if k == "spec_units":
        return {"nm": "Spectral axis in nm", "cm-1": "Spectral axis in cm⁻¹", "eV": "Spectral axis in eV"}[p["to"]]
    if k == "signal_units":
        return "Signal as ΔT/T (%)" if p["to"] == "dTT" else "Signal as ΔOD (mOD)"
    if k == "rebaseline":
        regs = ", ".join(f"{a:g}–{b:g}" for a, b in p.get("regions", []))
        return (f"Baseline per spectrum: {['constant', 'straight line', 'quadratic'][int(p.get('order', 0))]} "
                f"through {regs} (signal-free regions)")
    return k


def unit_at(raw_unit: str, steps: list, kind: str) -> str:
    """Spectral unit of the data at the point where a step of this kind is applied (its parameters are in this
    unit): the file's unit, unless an active spectral-units step comes before it in the list."""
    unit = raw_unit
    for s in steps[:insert_position(steps, kind)]:
        if s.get("enabled", True) and s["type"] == "spec_units":
            unit = s["params"]["to"]
    return unit


def range_in_unit(lo, hi, frm: str, to: str):
    """A spectral range [lo, hi] given in unit frm, expressed in unit to (sorted; nm ↔ cm⁻¹ ↔ eV reverse the order)."""
    a, b = convert_spec(np.array([float(lo), float(hi)]), frm, to)
    return float(min(a, b)), float(max(a, b))


def insert_position(steps: list, kind: str) -> int:
    rank = ORDER.index(kind)
    for i, s in enumerate(steps):
        if ORDER.index(s["type"]) > rank:
            return i
    return len(steps)


# ------------------------------------------------------------ chirp helpers
def chirp_fit(points, order, coeffs=None):
    """Time-zero curve. Either fitted through clicked points, or given directly as polynomial
    coefficients a0, a1, … in t0(λ) = a0 + a1·λ + a2·λ² + … (λ in the data’s units, CarpetView convention)."""
    if coeffs:
        c = [float(x) for x in coeffs]
        return lambda w: sum(ci * np.asarray(w, float) ** i for i, ci in enumerate(c))
    pts = np.asarray(points, float)
    if len(pts) < order + 1:
        raise ValueError(f"A polynomial of order {order} needs at least {order + 1} points.")
    wc = float(pts[:, 0].mean())
    c = np.polyfit((pts[:, 0] - wc) / 100.0, pts[:, 1], order)
    return lambda w: np.polyval(c, (np.asarray(w, float) - wc) / 100.0)


def _interp_rows(t, D, tnew_per_col):
    """For each column j, sample D[:, j] at times tnew_per_col[:, j] (clamped)."""
    out = np.empty((tnew_per_col.shape[0], D.shape[1]))
    for j in range(D.shape[1]):
        out[:, j] = np.interp(tnew_per_col[:, j], t, D[:, j])
    return out


def find_onsets(ds: Dataset, t0: float, t1: float):
    """Signal onset (50 % of the early maximum) per wavelength, for chirp suggestions."""
    rows = np.where((ds.t >= t0) & (ds.t <= t1))[0]
    if len(rows) < 4:
        raise ValueError("The onset search window contains fewer than 4 delays. Widen it.")
    pre = np.where(ds.t < t0)[0]
    step = max(1, ds.w.size // 160)
    pts = []
    for j in range(0, ds.w.size, step):
        y = ds.D[rows, j]
        sm = np.convolve(np.r_[y[0], y, y[-1]], np.ones(3) / 3, "valid")
        a = np.abs(sm)
        amax = a.max()
        if pre.size > 3 and amax < 6 * ds.D[pre, j].std():
            continue
        if amax <= 0:
            continue
        k = int(np.argmax(a >= 0.5 * amax))
        tc = ds.t[rows[k]]
        if k > 0:
            f = (0.5 * amax - a[k - 1]) / ((a[k] - a[k - 1]) or 1)
            tc = ds.t[rows[k - 1]] + f * (ds.t[rows[k]] - ds.t[rows[k - 1]])
        pts.append((float(ds.w[j]), float(tc)))
    if len(pts) < 5:
        raise ValueError("Too few wavelengths show a clear onset. Check the window and background subtraction.")
    pts = np.array(pts)
    # robust outlier rejection against a quadratic
    keep = np.ones(len(pts), bool)
    for _ in range(3):
        x = (pts[keep, 0] - pts[keep, 0].mean()) / 100
        c = np.polyfit(x, pts[keep, 1], 2)
        res = pts[:, 1] - np.polyval(c, (pts[:, 0] - pts[keep, 0].mean()) / 100)
        mad = np.median(np.abs(res[keep])) * 1.4826 + 1e-6
        keep = np.abs(res) < 3 * mad
    return pts[keep].tolist()


# ------------------------------------------------------------ apply
def _sel(ds, rows=None, cols=None):
    """Select delays and/or wavelengths, keeping the validity mask aligned."""
    m = ds.mask
    if rows is not None:
        ds.t, ds.D = ds.t[rows], ds.D[rows]
        m = None if m is None else m[rows]
    if cols is not None:
        ds.w, ds.D = ds.w[cols], ds.D[:, cols]
        m = None if m is None else m[:, cols]
    ds.mask = None if (m is None or m.all()) else m


def _and_mask(ds, ok):
    m = ds.valid & ok
    ds.mask = None if m.all() else m


def _block_mean(D, V, axis, n):
    """Average blocks of n along axis using only measured cells. Returns (values, any-valid mask)."""
    Dm = np.where(V, D, 0.0)
    if axis == 1:
        m = D.shape[1] // n
        s = Dm[:, :m * n].reshape(D.shape[0], m, n).sum(2)
        c = V[:, :m * n].reshape(D.shape[0], m, n).sum(2)
    else:
        m = D.shape[0] // n
        s = Dm[:m * n].reshape(m, n, D.shape[1]).sum(1)
        c = V[:m * n].reshape(m, n, D.shape[1]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(c > 0, s / np.maximum(c, 1), 0.0)
    return out, c > 0


def apply_step(ds: Dataset, step: dict, ctx: dict) -> Dataset:
    p, k = step["params"], step["type"]
    if k == "background":
        rows = ds.t <= p["before"]
        if rows.sum() >= 1:
            V = ds.valid[rows]
            cnt = V.sum(0)
            base = np.where(cnt > 0, np.where(V, ds.D[rows], 0.0).sum(0) / np.maximum(cnt, 1), 0.0)
            ds.D = ds.D - base
        else:
            ds.meta.setdefault("warnings", []).append("No delays fall before the background cutoff; nothing subtracted.")
    elif k == "solvent":
        sol = ctx.get("raw", {}).get(p["solvent_id"])
        if sol is None:
            ds.meta.setdefault("warnings", []).append("The solvent dataset is no longer loaded; solvent step skipped.")
            return ds
        S = sol.masked()
        if p.get("bg_before") is not None:
            r = sol.t <= p["bg_before"]
            if r.any():
                with np.errstate(all="ignore"):
                    S = S - np.nan_to_num(np.nanmean(S[r], axis=0))
        Sw = np.array([np.interp(ds.w, sol.w, np.nan_to_num(row), left=np.nan, right=np.nan) for row in S])
        Sw_ok = np.array([np.interp(ds.w, sol.w, np.isfinite(row).astype(float), left=0, right=0) for row in S]) > 1 - 1e-9
        Sw = np.where(Sw_ok, Sw, np.nan)
        St = np.array([np.interp(ds.t - p["shift"], sol.t, Sw[:, j], left=np.nan, right=np.nan) for j in range(ds.w.size)]).T
        St[(ds.t - p["shift"]) < sol.t.min()] = 0.0       # before the solvent scan starts its signal is zero (pre-pump)
        ok = np.isfinite(St)
        if not ok.all():
            ds.meta.setdefault("warnings", []).append(
                f"Solvent subtraction: {int((~ok).sum())} cells not covered by the solvent scan are marked as missing.")
        ds.D = ds.D - p["scale"] * np.where(ok, St, 0.0)
        _and_mask(ds, ok)
    elif k == "spectral_crop":
        _sel(ds, cols=(ds.w >= p["wmin"]) & (ds.w <= p["wmax"]))
    elif k == "mask":
        lo, hi = sorted((p["lo"], p["hi"]))
        ds.meta.setdefault("gaps", []).append((lo, hi))
        _sel(ds, cols=~((ds.w >= lo) & (ds.w <= hi)))
    elif k == "chirp":
        f = chirp_fit(p.get("points", []), p.get("order", 2), p.get("coeffs"))
        shift = f(ds.w)
        src = ds.t[:, None] + shift[None, :]
        inside = (src >= ds.t.min() - 1e-12) & (src <= ds.t.max() + 1e-12)
        V = _interp_rows(ds.t, ds.valid.astype(float), src) > 1 - 1e-9      # both neighbours measured
        ds.D = _interp_rows(ds.t, ds.D, src)
        ok = inside & V
        if not inside.all():
            ds.meta.setdefault("warnings", []).append(
                f"Chirp correction: {int((~inside).sum())} cells near the first/last delays would need data outside the "
                "measured range; they are marked as missing (ignored by fits, shown as gaps).")
        ds.mask = None
        _and_mask(ds, ok)
        ds.meta["chirp_calibration"] = {"source": p.get("source", "unspecified"),
                                        "reference": str(p.get("reference", ""))}
    elif k == "time_shift":
        ds.t = ds.t - p["dt"]
    elif k == "delay_crop":
        _sel(ds, rows=(ds.t >= p["tmin"]) & (ds.t <= p["tmax"]))
    elif k == "bin":
        n = int(p["n"])
        if n > 1:
            m = ds.w.size // n
            ds.w = ds.w[:m * n].reshape(m, n).mean(1)
            ds.D, V = _block_mean(ds.D, ds.valid, 1, n)
            ds.mask = None if V.all() else V
    elif k == "smooth":
        win = int(p["window"]) | 1
        if 3 <= win < ds.w.size:
            ds.D = savgol_filter(ds.D, win, 2, axis=1)
            if ds.mask is not None:          # anything computed from a missing cell is not measured either
                m = savgol_support_mask(ds.mask, win)
                ds.mask = None if m.all() else m
    elif k == "scale":
        ds.D = ds.D * p["factor"]
    elif k == "wavecal":
        pix = np.asarray(ds.meta.get("pixel", np.arange(ds.w.size)), float)
        ds.w = p["offset"] + p["slope"] * pix
        _sel(ds, cols=np.argsort(ds.w))
    elif k == "remove_delays":
        lo, hi = sorted((p["tmin"], p["tmax"]))
        _sel(ds, rows=~((ds.t >= lo) & (ds.t <= hi)))
    elif k == "time_scale":
        ds.t = ds.t * p["factor"]
    elif k == "smooth_time":
        n = int(p["n"])
        if n >= 1:
            V = ds.valid
            Dm = np.where(V, ds.D, 0.0)
            out, cnt = np.empty_like(ds.D), np.empty_like(ds.D)
            for i in range(ds.t.size):
                a, b = max(0, i - n), min(ds.t.size, i + n + 1)
                cnt[i] = V[a:b].sum(0)
                out[i] = Dm[a:b].sum(0) / np.maximum(cnt[i], 1)
            ds.D = out
            ds.mask = None if (cnt > 0).all() else cnt > 0
    elif k == "bin_time":
        n = int(p["n"])
        if n > 1:
            m = ds.t.size // n
            ds.t = ds.t[:m * n].reshape(m, n).mean(1)
            ds.D, V = _block_mean(ds.D, ds.valid, 0, n)
            ds.mask = None if V.all() else V
    elif k == "normalize":
        ds.D = normalize(ds, p["mode"], p.get("at", 0.0))
        ds.meta["signal_label"] = "Normalised signal"
    elif k == "signal_units":
        # explicit representation, not guessed from the label: "dA" (mOD) or "dTT" (%)
        cur = ds.meta.get("signal", "dA")
        if p["to"] == "dTT" and cur == "dA":
            ds.D = 100.0 * (10 ** (-ds.D / 1000.0) - 1.0)
            ds.meta["signal"], ds.meta["signal_label"] = "dTT", "ΔT/T (%)"
        elif p["to"] == "dA" and cur == "dTT":
            if np.any(ds.D[ds.valid] <= -100.0):
                raise ValueError("ΔT/T values of −100 % or below have no absorbance equivalent.")
            ds.D = -1000.0 * np.log10(np.clip(1.0 + ds.D / 100.0, 1e-12, None))
            ds.meta["signal"], ds.meta["signal_label"] = "dA", "ΔA (mOD)"
    elif k == "rebaseline":
        ds = rebaseline(ds, p.get("regions", []), int(p.get("order", 0)))
    elif k == "spec_units":
        ds.w = convert_spec(ds.w, ds.spec_unit, p["to"])
        ds.spec_unit = p["to"]
        _sel(ds, cols=np.argsort(ds.w))
        ds.meta["gaps"] = [tuple(sorted(convert_spec(np.array(g), "nm", p["to"]))) for g in ds.meta.get("gaps", [])]
    return ds


# ------------------------------------------------------------ units and normalisation
HC_EV_NM = 1239.841984


def convert_spec(x, frm, to):
    x = np.asarray(x, float)
    if frm == to:
        return x
    nm = x if frm == "nm" else (1e7 / x if frm == "cm-1" else HC_EV_NM / x)
    return nm if to == "nm" else (1e7 / nm if to == "cm-1" else HC_EV_NM / nm)


def normalize(ds, mode, at=0.0):
    D = ds.masked().copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "traces_max":
            d = np.nanmax(D, 0)
        elif mode == "traces_min":
            d = np.nanmin(D, 0)
        elif mode == "traces_at":
            d = D[int(np.argmin(np.abs(ds.t - at)))]
        elif mode == "spectra_max":
            d = np.nanmax(D, 1)[:, None]
        elif mode == "spectra_min":
            d = np.nanmin(D, 1)[:, None]
        elif mode == "spectra_at":
            d = D[:, int(np.argmin(np.abs(ds.w - at)))][:, None]
        elif mode == "global_max":
            d = np.nanmax(D)
        else:
            d = np.nanmin(D)
        tiny = max(1e-9 * (np.nanmax(np.abs(D)) or 1), 3 * noise_level(ds))   # never divide by noise
        d = np.where(np.abs(d) < tiny, np.nan, d)
        out = ds.D / d                       # placeholders scale with their trace
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------ merging spectral windows
def merge_preview(a: Dataset, b: Dataset, scale: float, shift: float, single_point: bool = False):
    """Join dataset b (second spectral window) to a. b is put on a's delays (after adding `shift` to its delays)
    and multiplied by `scale`. In the overlap the two are averaged, or, with single_point, cut at a's edge."""
    tb = b.t + shift
    Bm = b.masked()
    Bt = np.array([np.interp(a.t, tb, Bm[:, j], left=np.nan, right=np.nan) for j in range(b.w.size)]).T * scale
    lo, hi = max(a.w.min(), b.w.min()), min(a.w.max(), b.w.max())
    if hi <= lo:
        raise ValueError("The two datasets don’t overlap spectrally. Merging needs at least a few shared wavelengths.")
    a_hi = a.w.max() >= b.w.max()   # which one covers the red end
    w = np.unique(np.concatenate([a.w, b.w]))
    Aw = np.array([np.interp(w, a.w, r, left=np.nan, right=np.nan) for r in a.masked()])
    Bw = np.array([np.interp(w, b.w, r, left=np.nan, right=np.nan) for r in Bt])
    in_a, in_b = (w >= a.w.min()) & (w <= a.w.max()), (w >= b.w.min()) & (w <= b.w.max())
    D = np.where(in_a, Aw, Bw)
    ov = in_a & in_b
    if single_point:
        edge = a.w.min() if a_hi else a.w.max()
        use_b = (w < edge) if a_hi else (w > edge)
        D = np.where(use_b & in_b, Bw, D)
    else:
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            D[:, ov] = np.nanmean(np.stack([Aw[:, ov], Bw[:, ov]]), axis=0)
    # never fill with zeros: cells that neither measurement covers are marked as missing
    okc = np.isfinite(D).any(0)
    D, w = D[:, okc], w[okc]
    mask = np.isfinite(D)
    for j in np.where(~mask.all(0))[0]:
        good = mask[:, j]
        D[~good, j] = np.interp(a.t[~good], a.t[good], D[good, j])     # placeholder only
    meta = {"merged_from": [a.name, b.name], "merge_scale": scale, "merge_shift": shift}
    if not mask.all():
        meta["warnings"] = [f"{int((~mask).sum())} cells not covered by the measurements after the time shift are marked as missing."]
    return Dataset(a.t.copy(), w, D, f"{a.name} + {b.name}", a.spec_unit, meta, mask=None if mask.all() else mask), (lo, hi)


def merge_auto(a: Dataset, b: Dataset):
    """Scale factor and time shift that make b agree best with a in the spectral overlap.
    The shift is found from the signal onsets, then refined together with the scale by least squares."""
    lo, hi = max(a.w.min(), b.w.min()), min(a.w.max(), b.w.max())
    if hi <= lo:
        raise ValueError("The two datasets don’t overlap spectrally.")
    wo = np.linspace(lo, hi, max(3, min(40, int((a.w <= hi).sum() - (a.w < lo).sum()))))
    A = np.array([np.interp(wo, a.w, r) for r in a.D])
    B = np.array([np.interp(wo, b.w, r) for r in b.D])

    def cost(shift):
        Bt = np.array([np.interp(a.t, b.t + shift, B[:, j], left=np.nan, right=np.nan) for j in range(wo.size)]).T
        ok = np.isfinite(Bt).all(1)
        x, y = Bt[ok].ravel(), A[ok].ravel()
        sc = float(x @ y / max(x @ x, 1e-30))
        return float(((y - sc * x) ** 2).mean()), sc

    early = a.t[(a.t > -2) & (a.t < 5)]
    step = max(np.median(np.diff(early)) / 4 if early.size > 2 else 0.01, 0.002)
    grid = np.arange(-2.0, 2.0 + step, step)
    costs = [cost(s)[0] for s in grid]
    s0 = float(grid[int(np.argmin(costs))])
    fine = np.linspace(s0 - step, s0 + step, 41)
    s1 = float(fine[int(np.argmin([cost(s)[0] for s in fine]))])
    return cost(s1)[1], s1


# ------------------------------------------------------------ anisotropy
def anisotropy(par: Dataset, perp: Dataset, noise: float):
    """r = (S∥ − S⊥)/(S∥ + 2S⊥) and the magic-angle (isotropic) signal (S∥ + 2S⊥)/3, on par's grid.
    Where the isotropic signal is within 3× the noise, r is set to 0 (it would be meaningless)."""
    Pw = np.array([np.interp(par.w, perp.w, r) for r in perp.D])
    Pp = np.array([np.interp(par.t, perp.t, Pw[:, j]) for j in range(par.w.size)]).T
    # validity: a perpendicular value is measured only if every cell it was interpolated from was measured
    Vw = np.array([np.interp(par.w, perp.w, r.astype(float)) for r in perp.valid]) > 1 - 1e-9
    Vp = np.array([np.interp(par.t, perp.t, Vw[:, j].astype(float)) for j in range(par.w.size)]).T > 1 - 1e-9
    inside = (par.t[:, None] >= perp.t.min()) & (par.t[:, None] <= perp.t.max()) & \
             (par.w[None, :] >= perp.w.min()) & (par.w[None, :] <= perp.w.max())
    V = par.valid & Vp & inside
    iso = par.D + 2 * Pp
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (par.D - Pp) / iso
    r = np.where(np.abs(iso) > 3 * 3 * noise, r, 0.0)
    r = np.clip(np.nan_to_num(r), -1, 1)
    r = np.where(V, r, 0.0)
    mk = None if V.all() else V
    meta = {"signal_label": "Anisotropy r"}
    return (Dataset(par.t.copy(), par.w.copy(), r, f"anisotropy of {par.name}", par.spec_unit, meta, mask=mk),
            Dataset(par.t.copy(), par.w.copy(), np.where(V, iso / 3, 0.0), f"magic angle of {par.name}", par.spec_unit, {},
                    mask=None if mk is None else mk.copy()))


# ------------------------------------------------------------ wavelength calibration (holmium oxide etc.)
def read_two_columns(path):
    rows = []
    with open(path, errors="replace") as f:
        for l in f:
            parts = l.replace(",", " ").replace(";", " ").split()
            if len(parts) >= 2:
                try:
                    rows.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
    if len(rows) < 5:
        # a single row of numbers (one spectrum) is also accepted: pixel index becomes the x axis
        with open(path, errors="replace") as f:
            vals = [float(x) for x in f.read().replace(",", " ").split() if _isnum(x)]
        if len(vals) >= 5:
            return np.arange(len(vals), dtype=float), np.array(vals)
        raise ValueError(f"Couldn’t read two columns of numbers from {path}.")
    a = np.array(rows)
    return a[:, 0], a[:, 1]


def _isnum(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def calib_absorbance(filt, blank):
    with np.errstate(divide="ignore", invalid="ignore"):
        A = -np.log10(np.asarray(filt, float) / np.asarray(blank, float))
    return np.nan_to_num(A)


def _detrend(y, x):
    c = np.polyfit(x, y, 2)
    return y - np.polyval(c, x)


def calib_fit(A_meas, ref_w, ref_A, offset0, slope0):
    """Offset and slope (λ = offset + slope × pixel) that best match the measured absorbance to the reference.
    A wide grid search followed by least squares; broad baselines are removed from both spectra so only the
    sharp lines decide."""
    from scipy.optimize import least_squares
    pix = np.arange(A_meas.size, dtype=float)
    am = _detrend(A_meas, pix)
    am = am / (am.std() or 1)

    def model(p):
        w = p[0] + p[1] * pix
        r = np.interp(w, ref_w, ref_A, left=np.nan, right=np.nan)
        ok = np.isfinite(r)
        if ok.sum() < 10:
            return None, ok
        rr = np.full_like(w, np.nan)
        rr[ok] = _detrend(r[ok], w[ok])
        rr[ok] /= (rr[ok].std() or 1)
        return rr, ok

    def score(p):
        rr, ok = model(p)
        if rr is None:
            return -np.inf
        return float(np.corrcoef(am[ok], rr[ok])[0, 1])

    best = (score([offset0, slope0]), offset0, slope0)
    span = max(abs(slope0) * A_meas.size * 0.1, 5.0)
    for so in np.linspace(slope0 * 0.97, slope0 * 1.03, 13):
        for of in np.linspace(offset0 - span, offset0 + span, 161):
            sc = score([of, so])
            if sc > best[0]:
                best = (sc, of, so)

    def resid(p):
        rr, ok = model(p)
        if rr is None:
            return np.full(A_meas.size, 10.0)
        g = am[ok] @ rr[ok] / max(rr[ok] @ rr[ok], 1e-30)
        out = np.zeros(A_meas.size)
        out[ok] = am[ok] - g * rr[ok]
        return out

    sol = least_squares(resid, [best[1], best[2]], x_scale=[1.0, abs(slope0) * 0.01 + 1e-6])
    return float(sol.x[0]), float(sol.x[1]), score(sol.x)


# ------------------------------------------------------------ individual scans
def scan_stats(ds: Dataset, wl=None):
    """Per-scan stability numbers: late-time amplitude relative to the mean, onset shift, noise, pump power."""
    S, t, w = ds.scans, ds.t, ds.w
    n = S.shape[0]
    pre = t < -0.5
    import warnings as _w
    _w.filterwarnings("ignore", message="Mean of empty slice")
    S = np.asarray(S, float)
    Sb = S - (np.nanmean(S[:, pre], axis=1, keepdims=True) if pre.sum() >= 2 else 0)
    late = t > 5.0 if t.max() > 20 else t > 0.5 * t.max()   # after the fast dynamics
    mean = np.nanmean(Sb, axis=0)
    sig = np.abs(mean[late]).mean(0)
    cols = sig > np.percentile(sig, 60)
    amp = np.array([float(np.nanmean(Sb[k][late][:, cols] * np.sign(mean[late][:, cols]))) for k in range(n)])
    rel = amp / (amp.mean() or 1) - 1
    if wl is None:
        early = (t > -1) & (t < 5)
        steep = np.abs(np.diff(mean[early], axis=0)).max(0) if early.sum() > 2 else sig
        j = int(np.argmax(np.where(cols, steep, 0)))
    else:
        j = int(np.argmin(np.abs(w - wl)))
    onset = []
    for k in range(n):
        y = np.nan_to_num(np.abs(Sb[k, :, j]))
        win = (t > -2) & (t < 10)
        tt, yy = t[win], y[win]
        if yy.size < 3 or yy.max() <= 0:
            onset.append(np.nan)
            continue
        a = yy.max()
        i = int(np.argmax(yy >= 0.5 * a))
        if i == 0:
            onset.append(float(tt[0]))
            continue
        onset.append(float(tt[i - 1] + (0.5 * a - yy[i - 1]) / ((yy[i] - yy[i - 1]) or 1) * (tt[i] - tt[i - 1])))
    onset = np.array(onset)
    noise = np.array([float(np.nanstd(Sb[k][pre])) if pre.sum() >= 3 else np.nan for k in range(n)])
    pump = None if ds.scan_pump is None else ds.scan_pump.mean(1)
    return {"rel_amp": rel, "onset": onset, "onset_shift": onset - np.nanmedian(onset), "noise": noise,
            "pump": pump, "wl": float(w[j])}


def scans_combine(ds: Dataset, include, shifts):
    """Average the chosen scans after shifting each scan's delays by its time shift."""
    S = []
    for k in include:
        sk = ds.scans[k].astype(float).copy()
        if shifts[k]:
            # a shifted scan only covers delays inside its own measured range; elsewhere it has no value
            sk = np.array([np.interp(ds.t, ds.t + shifts[k], sk[:, j], left=np.nan, right=np.nan) for j in range(ds.w.size)]).T
        S.append(sk)
    S = np.array(S)
    V0 = ds.valid
    S[:, ~V0] = np.nan
    cnt = np.isfinite(S).sum(0)
    with np.errstate(all="ignore"):
        D = np.where(cnt > 0, np.nansum(S, axis=0) / np.maximum(cnt, 1), np.nan)
    mask = cnt > 0
    for j in np.where(~mask.all(0))[0]:
        good = mask[:, j]
        D[~good, j] = np.interp(ds.t[~good], ds.t[good], D[good, j]) if good.any() else 0.0
    # missing scan cells stay missing (NaN): the stored scans are the measurements, and the dataset is the mean of
    # the measured values at each cell
    out = Dataset(ds.t.copy(), ds.w.copy(), D, f"{ds.name} (scans {', '.join(str(k + 1) for k in include)})", ds.spec_unit,
                  {**{k: v for k, v in ds.meta.items() if k != "gaps"}, "scans_used": [k + 1 for k in include],
                   "scan_shifts_ps": [float(shifts[k]) for k in include]}, mask=None if mask.all() else mask)
    out.scans = S                       # the ALIGNED scans: their mean is exactly the dataset
    out.scan_pump = None if ds.scan_pump is None else ds.scan_pump[include]
    return out


def parse_regions(text):
    """'1500-1515, 1730-1745' → [[1500, 1515], [1730, 1745]] (any order of the two ends; 'to' and en dashes work)."""
    import re
    out = []
    for a, b in re.findall(r"([0-9]+(?:\.[0-9]*)?)\s*(?:-|–|to)\s*([0-9]+(?:\.[0-9]*)?)", text or ""):
        lo, hi = sorted((float(a), float(b)))
        if hi > lo:
            out.append([lo, hi])
    return out


def rebaseline(ds: Dataset, regions, order=0) -> Dataset:
    """Subtract, from every spectrum, a polynomial (order 0–2 in the spectral coordinate) fitted through the given
    signal-free regions. Removes offsets that change from delay to delay (heating of the solvent, thermal lensing,
    whole-spectrum pump fluctuations) — but also any real signal inside those regions, so they must be free of it."""
    order = int(min(max(order, 0), 2))
    sel = np.zeros(ds.w.size, bool)
    for lo, hi in regions:
        sel |= (ds.w >= min(lo, hi)) & (ds.w <= max(lo, hi))
    if sel.sum() < order + 2:
        ds.meta.setdefault("warnings", []).append(
            f"Baseline from signal-free regions: only {int(sel.sum())} spectral points in the regions given; at least "
            f"{order + 2} are needed for this polynomial. Nothing subtracted.")
        return ds
    span = max(float(np.ptp(ds.w)), 1e-12)
    xc = (ds.w - ds.w.mean()) / span
    X = np.stack([xc ** j for j in range(order + 1)], 1)
    V = ds.valid
    out = ds.D.copy()
    skipped = 0
    for i in range(ds.t.size):
        use = sel & V[i] & np.isfinite(ds.D[i])
        if use.sum() < order + 2:
            skipped += 1
            continue
        c, *_ = np.linalg.lstsq(X[use], ds.D[i, use], rcond=None)
        out[i] = ds.D[i] - X @ c
    ds.D = out
    if skipped:
        ds.meta.setdefault("warnings", []).append(
            f"Baseline from signal-free regions: {skipped} spectra had too few measured points in the regions and "
            "were left unchanged.")
    return ds


def apply_pipeline(raw: Dataset, steps: list, ctx: dict, stop_before_type: str | None = None) -> Dataset:
    ds = raw.copy()
    ds.meta["pixel"] = np.arange(ds.w.size)
    ds.meta["gaps"] = []
    ds.meta["warnings"] = []
    for s in steps:
        if stop_before_type and s["type"] == stop_before_type:
            break
        if s.get("enabled", True):
            ds = apply_step(ds, s, ctx)
    if ds.t.size < 4 or ds.w.size < 2:
        raise ValueError("The current processing leaves too little data (check ranges and removed regions).")
    return ds


# ------------------------------------------------------------ artifact detection
def noise_level(ds: Dataset) -> float:
    """Robust per-point noise in mOD: the larger of the pre-time-zero scatter and the
    second-difference (pixel-to-pixel) estimate at late delays."""
    est = []
    Dm = ds.masked()
    pre = Dm[ds.t < -0.3] if ds.t[0] < -0.3 else np.empty((0, ds.w.size))
    if pre.shape[0] >= 4 and np.isfinite(pre).sum() >= 8:
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            dev = pre - np.nanmedian(pre, axis=0)
        dev = dev[np.isfinite(dev)]
        mad = 1.4826 * np.median(np.abs(dev)) + 1e-12
        est.append(float(dev[np.abs(dev) < 5 * mad].std()))
    late = Dm[ds.t > max(ds.t[-1] * 0.05, 1.0)] if ds.t[-1] > 1 else Dm[-max(3, ds.t.size // 4):]
    if late.shape[1] >= 5 and late.shape[0] >= 1:
        d2 = late[:, 2:] - 2 * late[:, 1:-1] + late[:, :-2]
        d2 = d2[np.isfinite(d2)]                       # missing cells never enter the noise estimate
        if d2.size:
            est.append(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6))
    return float(max(est)) if est else float(np.std(ds.D) * 0.01 + 1e-9)


def scatter_evidence(ds, lo, hi):
    """Why the region lo–hi looks contaminated by scattered pump light, or "" if it doesn't."""
    sel = (ds.w >= lo) & (ds.w <= hi)
    if sel.sum() < 2:
        return ""
    if ds.t[0] < -0.3 and (ds.t < -0.3).sum() >= 3:
        pre = ds.D[ds.t < -0.3]
        nz = pre.std(0) + 1e-12
        med = np.median(nz)
        if np.median(nz[sel]) > 1.8 * med:
            return f"noise {np.median(nz[sel]) / med:.1f}× higher than elsewhere"
        off = np.abs(pre.mean(0))
        if np.median(off[sel]) > max(5 * med / np.sqrt(pre.shape[0]), 0.05 * np.percentile(np.abs(ds.D), 99.5)):
            return "signal before time zero"
    if any(a <= hi and lo <= b for a, b, _, _ in static_features(ds)):
        return "a fixed narrow feature"
    return ""


def suggest_masks(ds: Dataset, pump_nm: float | None = None, skipped: list | None = None):
    """Spectral regions that carry signal before time zero (scatter) or sit at the pump wavelength
    or its second diffraction order."""
    out = []
    if ds.spec_unit == "nm" and pump_nm:
        for lam, why in ((pump_nm, "pump scatter"), (2 * pump_nm, "pump scatter, 2nd diffraction order")):
            if ds.w.min() - 15 <= lam <= ds.w.max() + 15:
                ev = scatter_evidence(ds, lam - 15, lam + 15)
                if ev:
                    out.append([float(lam - 15), float(lam + 15), f"{why}: {ev}"])
                elif skipped is not None:
                    skipped.append(f"{lam:.0f} nm ({why}) is inside the range, but the data show no scatter there "
                                   "(no extra noise, no signal before time zero, no fixed narrow feature), so it was kept.")
    if ds.t[0] < -0.3:
        pre = ds.D[ds.t < -0.3]
        if pre.shape[0] >= 3:
            mu = np.abs(np.median(pre, axis=0))
            sig = noise_level(ds)
            peak = np.percentile(np.abs(ds.D), 99.5)
            bad = mu > max(8 * sig, 0.08 * peak)
            j = 0
            while j < bad.size:
                if bad[j]:
                    k = j
                    while k + 1 < bad.size and bad[k + 1]:
                        k += 1
                    lo, hi = ds.w[max(0, j - 2)], ds.w[min(bad.size - 1, k + 2)]
                    if not any(a <= lo and hi <= b for a, b, _ in out):
                        out.append([float(lo), float(hi), "signal before time zero (scatter)"])
                    j = k + 1
                else:
                    j += 1
    # merge overlaps
    out.sort()
    merged = []
    for a, b, why in out:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
            if why not in merged[-1][2]:
                merged[-1][2] += "; " + why
        else:
            merged.append([a, b, why])
    return merged


def static_features(ds, edge=8, max_width=6):
    """Narrow spectral features (a few pixels wide) with the same shape at every delay after time zero.
    Real transient-absorption bands are almost always broader; a narrow feature that never changes is usually
    instrumental (a detector pixel, or a sharp feature in the probe light). Returns [(lo, hi, size_mOD, percent)]."""
    from scipy.signal import savgol_filter
    if is_infrared(ds):
        return []          # infrared bands are narrow by nature; this check is for white-light (UV-visible) probes
    nw = ds.w.size
    if nw < 2 * edge + 20 or ds.t.max() <= 1:
        return []
    win = min(15, (nw // 4) * 2 + 1)
    wins = [(0.3, 2), (2, 30), (30, 500), (500, np.inf)]
    R, S = [], []
    for a, b in wins:
        rows = (ds.t > a) & (ds.t < b)
        if rows.sum() < 2:
            continue
        s = ds.D[rows].mean(0)
        R.append(s - savgol_filter(s, win, 2))
        S.append(s)
    if len(R) < 3:
        return []
    R, S = np.array(R), np.array(S)
    sig = 1.4826 * np.median(np.abs(R - np.median(R, axis=1, keepdims=True)), axis=1, keepdims=True) + 1e-12
    z = R / sig
    same = (np.all(z > 6, axis=0) | np.all(z < -6, axis=0))
    same[:edge] = False
    same[-edge:] = False
    same &= np.abs(S).mean(0) > 3 * sig.mean()
    out = []
    j = 0
    while j < nw:
        if same[j]:
            k = j
            while k + 1 < nw and (same[k + 1] or (k + 2 < nw and same[k + 2])):
                k += 1 if same[k + 1] else 2
            if k - j + 1 <= max_width:
                c = j + int(np.argmax(np.abs(R[:, j:k + 1]).mean(0)))
                size = float(R[:, c].mean())
                pct = float(100 * np.abs(R[:, c] / np.where(np.abs(S[:, c]) > 0, S[:, c], np.nan)).mean())
                lo, hi = ds.w[max(0, j - 1)], ds.w[min(nw - 1, k + 1)]
                out.append((float(lo), float(hi), size, pct))
            j = k + 1
        else:
            j += 1
    return out


def is_infrared(ds):
    """Mid-IR probe: chirp is negligible and vibrational bands are narrow by nature."""
    if ds.spec_unit == "cm-1":
        return True
    if ds.spec_unit == "nm":
        return float(np.min(ds.w)) > 2000
    if ds.spec_unit == "eV":
        return float(np.max(ds.w)) < 0.6
    return False


def _rise_10_90(tt, y):
    """10–90 % rise time of the first maximum of |y| (y smoothed), or None."""
    if y.size < 8:
        return None, 0.0
    ys = np.convolve(np.r_[y[:2], y, y[-2:]], np.ones(5) / 5, "valid")
    k = int(np.argmax(np.abs(ys)))
    A = ys[k]
    if k < 2 or A == 0:
        return None, abs(A)
    z = ys[:k + 1] * np.sign(A) / abs(A)

    def cross(level):
        i = np.where(z >= level)[0]
        if not i.size or i[0] == 0:
            return None
        i = i[0]
        return tt[i - 1] + (level - z[i - 1]) / ((z[i] - z[i - 1]) or 1) * (tt[i] - tt[i - 1])
    a, b = cross(0.1), cross(0.9)
    return (b - a if a is not None and b is not None and b > a else None), abs(A)


def irf_upper_bound(ds):
    """Upper limit on the IRF FWHM (ps) from how fast the signal rises. However slow the kinetics, no signal can
    rise faster than the instrument allows, so the rise time bounds the IRF from above (10–90 % rise of a step
    convolved with a Gaussian = 1.088 × FWHM). Uses the median over clean channels and a high signal-to-noise
    projection onto the early spectrum; the smaller valid estimate is returned. None if it can't be estimated."""
    t = ds.t
    if t.min() > -0.5:
        return None
    noise = noise_level(ds)
    early = (t > max(t.min(), -20.0)) & (t < 15)
    tt = t[early]
    est = []
    rises = []
    for j in range(ds.w.size):
        r, A = _rise_10_90(tt, ds.D[early, j])
        if r is not None and A > 6 * noise:
            rises.append(r)
    if len(rises) >= 5:
        est.append(float(np.median(rises)) / 1.088)
    s = ds.D[(t > 0.5) & (t < 5)].mean(0) if ((t > 0.5) & (t < 5)).sum() >= 2 else None
    if s is not None and np.linalg.norm(s) > 0:
        y = ds.D[early] @ s / (s @ s)
        nproj = noise / np.sqrt(max(1.0, (s @ s) / max(np.abs(s).max() ** 2, 1e-30)))
        r, A = _rise_10_90(tt, y)
        if r is not None and A > 6 * nproj:
            est.append(r / 1.088)
    est = [e for e in est if e > 0]
    return float(min(est)) if est else None


def band_dynamics(ds, lo, hi, sign=None):
    """Position (centre of mass), width and area of one band over time, inside lo–hi. sign = +1 for an
    absorption band, −1 for a bleach (chosen from the late-time signal if None). Only delays where the band is
    clearly above the noise are kept. Returns a dict of arrays."""
    sel = (ds.w >= min(lo, hi)) & (ds.w <= max(lo, hi))
    if sel.sum() < 3:
        raise ValueError("Choose a range that contains at least 3 spectral points.")
    w, D = ds.w[sel], ds.masked()[:, sel]
    complete = np.isfinite(D).all(1)            # a band position needs the whole band measured
    D = np.nan_to_num(D)
    if sign is None:
        late = D[ds.t > max(1.0, 0.1 * ds.t.max())].mean(0) if (ds.t > 1).any() else D.mean(0)
        sign = 1.0 if late.sum() >= 0 else -1.0
    S = np.clip(sign * D, 0, None)
    area = S.sum(1) * float(np.median(np.abs(np.diff(w))))
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = (S * w).sum(1) / S.sum(1)
        width = np.sqrt(np.clip((S * (w - centre[:, None]) ** 2).sum(1) / S.sum(1), 0, None))
    noise = noise_level(ds)
    area_noise = noise * np.sqrt(sel.sum()) * float(np.median(np.abs(np.diff(w))))
    ok = (area > 6 * area_noise) & np.isfinite(centre) & (ds.t > 0) & complete
    area = np.where(complete, area, np.nan)
    centre = np.where(complete, centre, np.nan)
    width = np.where(complete, width, np.nan)
    return {"t": ds.t, "centre": centre, "width": width, "area": area, "ok": ok, "sign": sign,
            "unit": ds.spec_short}


def fit_shift(t, y, ok, t_from=0.0):
    """y(t) = y_inf + Δ·exp(−t/τ) for the band position (or width). Returns (tau, tau_err, y_inf, delta, curve) or None."""
    import warnings
    from scipy.optimize import curve_fit
    m = ok & (t >= t_from)
    if m.sum() < 6:
        return None
    tt, yy = t[m], y[m]
    f = lambda x, yi, d, tau: yi + d * np.exp(-x / tau)  # noqa: E731
    best = None
    for tau0 in np.geomspace(max(tt.min(), 0.1), tt.max(), 6):
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                p, cov = curve_fit(f, tt, yy, p0=[yy[-3:].mean(), yy[0] - yy[-3:].mean(), tau0], maxfev=4000)
            r = float(((f(tt, *p) - yy) ** 2).sum())
            if p[2] > 0 and (best is None or r < best[0]):
                best = (r, p, cov)
        except Exception:  # noqa: BLE001
            pass
    if best is None:
        return None
    _, p, cov = best
    err = float(np.sqrt(max(cov[2, 2], 0))) if np.all(np.isfinite(cov)) else np.nan
    if not (np.isfinite(err) and err < 0.5 * p[2] and tt.min() < p[2] < 3 * tt.max()):
        return None          # not determined by the data
    return float(p[2]), err, float(p[0]), float(p[1]), f(t, *p)


def fill_from_measured(D, t, valid):
    """Placeholder values computed ONLY from measured cells: linear interpolation along the delay axis from the
    neighbouring measured delays (nearest measured value at the ends; 0 for a wavelength with nothing measured).
    Used where a complete matrix is unavoidable (SVD screening, starting guesses); fits never use these values."""
    out = np.array(D, float)
    V = np.asarray(valid, bool)
    for j in np.where(~V.all(0))[0]:
        ok = V[:, j]
        out[~ok, j] = np.interp(t[~ok], t[ok], out[ok, j]) if ok.any() else 0.0
    return out


def with_missing(D, t, base_mask=None):
    """A matrix that may contain NaN (e.g. an average of scans with missing cells) → (filled matrix, mask or None)."""
    D = np.asarray(D, float)
    V = np.isfinite(D)
    if base_mask is not None:
        V &= np.asarray(base_mask, bool)
    if V.all():
        return D, None
    return fill_from_measured(np.where(V, D, 0.0), t, V), V


def savgol_support_mask(valid, win):
    """Which outputs of a Savitzky–Golay filter along axis 1 (scipy's default 'interp' edge mode) depend only on
    measured inputs. Interior points use a centred window; the first/last win//2 points are evaluated from a
    polynomial fitted to the whole first/last window, so they depend on all of it."""
    V = np.asarray(valid, bool)
    n = V.shape[1]
    h = win // 2
    bad = ~V
    out = np.ones_like(V)
    cs = np.concatenate([np.zeros((V.shape[0], 1), int), np.cumsum(bad, axis=1)], axis=1)
    for j in range(n):
        if j < h:
            a, b = 0, win
        elif j > n - 1 - h:
            a, b = n - win, n
        else:
            a, b = j - h, j + h + 1
        out[:, j] = (cs[:, b] - cs[:, a]) == 0
    return out



def pre_pump_cut(ds):
    """Latest delay that is safely before the pump-induced rise. With a broad time response (several ps in many
    UV-pump/IR-probe measurements) delays shortly before time zero already contain rising signal, so a fixed
    "−0.5 ps" would mistake the rise for a baseline offset. The cut is placed 1.5 response widths (≈ 3.5σ) before
    the half-rise point; it is never later than −0.5 ps."""
    t = np.asarray(ds.t, float)
    cut = -0.5
    try:
        fw = irf_upper_bound(ds) or 0.3
        early = (t > 0.5) & (t < 5)
        if early.sum() >= 2:
            s = ds.D[early].mean(0)
            if np.linalg.norm(s) > 0:
                y = ds.D @ s / (s @ s)
                win = t < 15
                peak = np.max(y[win]) if win.any() else 0.0
                if peak > 0:
                    above = np.where(win & (y >= 0.5 * peak))[0]
                    # only a real rise counts: the signal must start clearly below half its peak (a constant offset,
                    # or data that start after excitation, have no rise to protect, so −0.5 ps stays)
                    if above.size and above[0] >= 2 and np.all(y[:above[0]] < 0.5 * peak):
                        cut = min(cut, float(t[above[0]]) - 1.5 * max(fw, 0.3))
    except Exception:  # noqa: BLE001  (never let a diagnostic helper break the checks)
        cut = -0.5
    return cut
