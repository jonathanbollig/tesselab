"""File import/export for transient absorption data.

Internal conventions: delays in ps, spectral axis in nm (or cm^-1), signal in mOD.
Rows of D are delays, columns are spectral points.
"""
from __future__ import annotations

import os
import json
import re
import struct
from dataclasses import dataclass, field

import numpy as np

SPEC_LABELS = {"nm": "Wavelength (nm)", "cm-1": "Wavenumber (cm⁻¹)", "eV": "Photon energy (eV)"}
TIME_FACTORS = {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6}
SIGNAL_FACTORS = {"mOD": 1.0, "OD": 1e3, "uOD": 1e-3}


@dataclass
class Dataset:
    t: np.ndarray          # delays (ps), ascending
    w: np.ndarray          # spectral axis, ascending
    D: np.ndarray          # ΔA (mOD), shape (len(t), len(w))
    name: str = "data"
    spec_unit: str = "nm"  # "nm", "cm-1" or "eV"
    meta: dict = field(default_factory=dict)
    scans: np.ndarray | None = None      # (n_scans, len(t), len(w)) individual scans, if the file had them
    scan_pump: np.ndarray | None = None  # (n_scans, len(t)) pump power per spectrum, if recorded
    mask: np.ndarray | None = None       # (len(t), len(w)) True where a value was actually measured; None = all

    def copy(self) -> "Dataset":
        return Dataset(self.t.copy(), self.w.copy(), self.D.copy(), self.name, self.spec_unit, dict(self.meta),
                       None if self.scans is None else self.scans, None if self.scan_pump is None else self.scan_pump,
                       None if self.mask is None else self.mask.copy())

    @property
    def valid(self) -> np.ndarray:
        """Boolean map of measured cells (all True when nothing is missing)."""
        return np.ones(self.D.shape, bool) if self.mask is None else self.mask

    @property
    def n_missing(self) -> int:
        return 0 if self.mask is None else int((~self.mask).sum())

    def masked(self) -> np.ndarray:
        """D with missing cells as NaN (for plots and exports)."""
        return self.D if self.mask is None else np.where(self.mask, self.D, np.nan)

    @property
    def spec_label(self) -> str:
        return SPEC_LABELS.get(self.spec_unit, "Wavelength (nm)")

    @property
    def spec_short(self) -> str:
        return {"cm-1": "cm⁻¹", "eV": "eV"}.get(self.spec_unit, "nm")

    @property
    def signal_label(self) -> str:
        return self.meta.get("signal_label", "ΔA (mOD)")

    def sorted(self) -> "Dataset":
        ti, wi = np.argsort(self.t, kind="stable"), np.argsort(self.w, kind="stable")
        sc = None if self.scans is None else self.scans[:, ti][:, :, wi]
        sp = None if self.scan_pump is None else self.scan_pump[:, ti]
        mk = None if self.mask is None else self.mask[np.ix_(ti, wi)]
        return Dataset(self.t[ti], self.w[wi], self.D[np.ix_(ti, wi)], self.name, self.spec_unit, self.meta, sc, sp, mk)


@dataclass
class ImportResult:
    """Parsed matrix before units/orientation are settled, plus what was detected."""
    fmt: str
    ax0: np.ndarray        # first-column axis (row labels)
    ax1: np.ndarray        # header-row axis (column labels)
    M: np.ndarray          # values, shape (len(ax0), len(ax1))
    rows_are_delays: bool
    time_unit: str
    signal_unit: str
    spec_unit: str
    notes: list = field(default_factory=list)
    preview: str = ""
    experimental: bool = False
    meta: dict = field(default_factory=dict)

    scans: np.ndarray | None = None      # raw-file only: per-scan ΔOD, (n_scans, len(ax0), len(ax1)) in mOD
    scan_pump: np.ndarray | None = None

    def to_dataset(self, rows_are_delays=None, time_unit=None, signal_unit=None, spec_unit=None, name="data") -> Dataset:
        rad = self.rows_are_delays if rows_are_delays is None else rows_are_delays
        tu = time_unit or self.time_unit
        su = signal_unit or self.signal_unit
        sp = spec_unit or self.spec_unit
        if rad:
            t, w, D = self.ax0, self.ax1, self.M
        else:
            t, w, D = self.ax1, self.ax0, self.M.T
        t, w, D = np.asarray(t, float), np.asarray(w, float), np.asarray(D, float)
        # sort BEFORE filling gaps: interpolation needs increasing delays
        ti, wi = np.argsort(t, kind="stable"), np.argsort(w, kind="stable")
        t, w, D = t[ti], w[wi], D[np.ix_(ti, wi)]
        D, t, w, gap_note, kt, kw, mask = _fill_gaps(D, t, w)
        meta = {"source_format": self.fmt, **self.meta}
        ds = Dataset(t * TIME_FACTORS[tu], w, D * SIGNAL_FACTORS[su], name, sp, meta, mask=mask)
        if np.unique(t).size < t.size:
            ds.meta.setdefault("import_notes", []).append("Some delays occur more than once in the file.")
        if gap_note:
            ds.meta.setdefault("import_notes", []).append(gap_note)
        if self.scans is not None and rad:
            sc = np.asarray(self.scans, float)[:, ti][:, :, wi][:, kt][:, :, kw] * SIGNAL_FACTORS[su]
            ds.scans = sc       # missing cells in a scan stay NaN: they were not measured in that scan
            ds.scan_pump = None if self.scan_pump is None else np.asarray(self.scan_pump)[:, ti][:, kt]
        return ds


# ---------------------------------------------------------------- helpers
def _fill_gaps(D, t, w):
    """Empty cells (NaN). Expects t sorted ascending. Delays or wavelengths that are mostly empty are dropped.
    Every other empty cell is kept and MARKED as missing in the returned mask: it is ignored by all fits and shown
    as a gap. A placeholder value is stored there only so the matrix stays rectangular (linear interpolation inside
    a trace, the nearest measured value at its ends); it is never treated as a measurement.
    Returns (D, t, w, note, kept_delay_index, kept_wavelength_index, mask or None)."""
    D = np.array(D, float)
    it, iw = np.arange(t.size), np.arange(w.size)
    bad = ~np.isfinite(D)
    if not bad.any():
        return D, t, w, "", it, iw, None
    n0 = int(bad.sum())
    keep_t = bad.mean(1) <= 0.2
    keep_w = bad.mean(0) <= 0.5
    dropped_t, dropped_w = list(t[~keep_t]), int((~keep_w).sum())
    D, t, w, it, iw = D[np.ix_(keep_t, keep_w)], t[keep_t], w[keep_w], it[keep_t], iw[keep_w]
    mask = np.isfinite(D)
    for j in np.where(~mask.all(0))[0]:
        ok = mask[:, j]
        D[~ok, j] = np.interp(t[~ok], t[ok], D[ok, j]) if ok.sum() >= 1 else 0.0
    parts = [f"{n0} empty cells in the file"]
    if dropped_t:
        parts.append(f"delay{'s' if len(dropped_t) > 1 else ''} {', '.join(f'{x:.4g}' for x in sorted(dropped_t))} left out (mostly empty)")
    if dropped_w:
        parts.append(f"{dropped_w} mostly empty wavelength{'s' if dropped_w > 1 else ''} left out")
    nm = int((~mask).sum())
    if nm:
        parts.append(f"{nm} cell{'s' if nm > 1 else ''} marked as missing: ignored by every fit and shown as gaps (never extrapolated or set to zero)")
    return D, t, w, "; ".join(parts) + ".", it, iw, (mask if nm else None)


_SPLIT = re.compile(r"\s*[,;\t]\s*|\s+")


def _tok(line: str):
    s = line.strip()
    if not s:
        return []
    cells = _SPLIT.split(s)
    while cells and cells[-1] == "":
        cells.pop()
    return cells


def _num(c: str) -> float:
    try:
        return float(c)
    except ValueError:
        return float("nan")


def _unit_from_title(title: str):
    t = title.lower()
    for u in ("fs", "ps", "ns", "us", "µs", "μs"):
        if re.search(r"[\(\[\s]" + u + r"[\)\]\s]?", t + " "):
            return {"µs": "us", "μs": "us"}.get(u, u)
    return None


def _looks_like_delay(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    pos = a[a > 0]
    ratio = pos.max() / pos.min() if pos.size else 1.0
    score = (100 if a.min() < 0 else 0) + 10 * np.log10(ratio)
    if a.max() > 200 and ratio < 10:
        score -= 50
    return score


def _parse_text_matrix(lines):
    """Find the header row of axis values and the numeric block below it."""
    toks = [_tok(l) if not l.lstrip().startswith(("#", "%", "!")) else [] for l in lines]
    h = -1
    for i in range(len(toks) - 1):
        c = toks[i]
        if len(c) < 3:
            continue
        vals = [_num(x) for x in c[1:]]
        nx = toks[i + 1]
        if sum(np.isfinite(vals)) >= 0.9 * (len(c) - 1) and nx and np.isfinite(_num(nx[0])) and len(nx) >= len(c) - 1:
            h = i
            break
    if h < 0:
        raise ValueError("No header row of axis values was found. The file needs one row with one axis "
                         "(e.g. wavelengths) and one column with the other (e.g. delays).")
    header = toks[h]
    rows, end = [], len(toks)
    for i in range(h + 1, len(toks)):
        c = toks[i]
        if not c or not np.isfinite(_num(c[0])) or len(c) < 2:
            if len(rows) > 2:
                end = i
                break
            continue
        if len(c) < len(header):           # trailing empty cells (missing values) were stripped: pad them back
            c = c + [""] * (len(header) - len(c))
        rows.append(c)
    if len(rows) < 3:
        raise ValueError("Fewer than 3 data rows were found below the header row.")
    n1 = len(rows[0]) - 1
    ax1 = np.array([_num(x) for x in (header if len(header) == n1 else header[1:])][:n1], float)
    ax0 = np.array([_num(r[0]) for r in rows], float)
    M = np.full((len(rows), len(ax1)), np.nan)
    for i, r in enumerate(rows):
        v = [_num(x) for x in r[1:1 + len(ax1)]]
        M[i, :len(v)] = v
    keep = np.isfinite(ax1)
    return h, end, ax0, ax1[keep], M[:, keep]


# ---------------------------------------------------------------- readers
def read_text(path: str) -> ImportResult:
    with open(path, "r", errors="replace") as f:
        text = f.read()
    lines = text.splitlines()
    head = "\n".join(lines[:6])
    h, end, ax0, ax1, M = _parse_text_matrix(lines)
    notes, meta = [], {}
    titles = {}
    for l in lines[:h]:
        m = re.match(r"\s*([XY])AxisTitle\s+(.*)", l)
        if m:
            titles[m.group(1)] = m.group(2).strip()
    trailing = [l.strip() for l in lines[end:] if l.strip()]
    own = next((l for l in lines[:h] if l.startswith(EXPORT_TAG)), None)
    if trailing:
        meta["trailing_metadata"] = trailing[:200]

    fmt = "Generic text matrix"
    time_unit, rows_are_delays = "ps", None
    if titles:
        fmt = "Harpia (Light Conversion) .dat"
        xt, yt = titles.get("X", ""), titles.get("Y", "")
        meta["axis_titles"] = titles
        if "delay" in yt.lower() or "time" in yt.lower():
            rows_are_delays = True
            time_unit = _unit_from_title(yt) or "ps"
        elif "delay" in xt.lower() or "time" in xt.lower():
            rows_are_delays = False
            time_unit = _unit_from_title(xt) or "ps"
        notes.append(f"Axis titles in file: X = “{xt}”, Y = “{yt}”.")
    elif trailing:
        fmt = "Surface Xplorer CSV (matrix + metadata)"
        notes.append(f"{len(trailing)} metadata lines after the matrix were kept with the dataset.")
        txt = " ".join(trailing).lower()
        done = [x for x in ("Background subtracted", "Chirp corrected", "cropped") if x.lower() in txt]
        if done:
            notes.append("Surface Xplorer already applied: " + ", ".join(d.lower() for d in done) + ".")
    if rows_are_delays is None:
        rows_are_delays = _looks_like_delay(ax0) >= _looks_like_delay(ax1)
        notes.append("Orientation detected from the axis values (the axis with negative values or spanning several decades is taken as delay).")

    spec = ax1 if rows_are_delays else ax0
    spec_unit = "cm-1" if (spec.min() > 900 and spec.max() < 5000 and "nm" not in str(titles)) else "nm"
    nonnum = int(np.isnan(M).sum())
    if nonnum:
        notes.append(f"{nonnum} empty or non-numeric cells: delays that are mostly empty will be left out, other gaps "
                     "filled from neighbouring delays.")
    big = np.nanmax(np.abs(M)) if M.size else 0
    signal_unit = "mOD"
    if own is not None:
        # our own export states its units: never guess them from the size of the values
        fmt = "TA Workbench matrix export"
        rows_are_delays, time_unit = True, "ps"
        spec_unit = "cm-1" if "spectral: cm-1" in own else ("eV" if "spectral: eV" in own else "nm")
        if "dTT_percent" in own:
            meta["signal"], meta["signal_label"] = "dTT", "ΔT/T (%)"
        notes.append("Units read from the file header (TA Workbench export).")
        for line in lines[:h]:
            if line.startswith("# chirp_calibration: "):
                try:
                    record = json.loads(line.split(": ", 1)[1])
                    if isinstance(record, dict) and isinstance(record.get("source"), str):
                        meta["chirp_calibration"] = {"source": record["source"], "reference": str(record.get("reference", ""))}
                        notes.append("Recorded chirp provenance retained; this is not independent validation.")
                except (ValueError, TypeError):
                    notes.append("The chirp provenance comment could not be read.")
        return ImportResult(fmt, ax0, ax1, M, True, "ps", "mOD", spec_unit, notes, head, False, meta)
    if big < 0.5:
        signal_unit = "OD"
        notes.append("The file doesn’t state its signal unit. All values are below 0.5, so they are assumed to be OD and "
                     "converted to mOD. This is a guess from the size of the values: change it if it’s wrong.")
    elif "Harpia" in fmt:
        notes.append("Harpia matrices are in mOD.")
    return ImportResult(fmt, ax0, ax1, M, rows_are_delays, time_unit, signal_unit, spec_unit, notes, head, False, meta)


def read_ufs(path: str) -> ImportResult:
    """Surface Xplorer .ufs (binary, big-endian). Verified against a Surface Xplorer CSV export of the same
    measurement (all values identical within the CSV's rounding).

    Layout assumed: version string, then for each of two axes: label string, units string,
    int32 count, float64 values; then data label string, three int32 dims, float64 matrix, metadata string.
    Strings are int32 length-prefixed.
    """
    with open(path, "rb") as f:
        b = f.read()
    pos = 0

    def rd_str():
        nonlocal pos
        (n,) = struct.unpack_from(">I", b, pos)
        if n > 10_000_000 or pos + 4 + n > len(b):
            raise ValueError("string length out of range")
        s = b[pos + 4:pos + 4 + n].decode("latin-1", "replace")
        pos += 4 + n
        return s

    def rd_axis():
        nonlocal pos
        label, units = rd_str(), rd_str()
        (n,) = struct.unpack_from(">I", b, pos)
        pos += 4
        if n < 1 or n > 1_000_000:
            raise ValueError("axis length out of range")
        v = np.frombuffer(b, ">f8", n, pos).astype(float)
        pos += 8 * n
        return label, units, v

    try:
        version = rd_str()
        l1, u1, a1 = rd_axis()
        l2, u2, a2 = rd_axis()
        dlabel = rd_str()
        dims = struct.unpack_from(">III", b, pos)
        pos += 12
        n = dims[1] * dims[2]
        if {dims[1], dims[2]} != {len(a1), len(a2)}:
            raise ValueError(f"matrix size {dims[1]}×{dims[2]} does not match the axes ({len(a1)}, {len(a2)})")
        M = np.frombuffer(b, ">f8", n, pos).astype(float).reshape(dims[1], dims[2])
        pos += 8 * n
        meta_txt = ""
        try:
            meta_txt = rd_str()
        except Exception:
            pass
    except (struct.error, ValueError) as e:
        raise ValueError(f"This .ufs file doesn’t match the expected layout ({e}). Export it from Surface Xplorer as CSV "
                         "and load that instead, and please share the file so the reader can be fixed.")
    for a in (a1, a2):
        if not np.all(np.isfinite(a)):
            raise ValueError("The .ufs axes contain invalid numbers, so the file layout was not read correctly.")
    # orient so rows follow axis 2 if dims say so
    if M.shape == (len(a1), len(a2)):
        ax0, ax1 = a1, a2
        lab0, lab1, un0, un1 = l1, l2, u1, u2
    else:
        ax0, ax1 = a2, a1
        lab0, lab1, un0, un1 = l2, l1, u2, u1
    rows_are_delays = "time" in lab0.lower() or "delay" in lab0.lower() or (
        not ("time" in lab1.lower() or "delay" in lab1.lower()) and _looks_like_delay(ax0) >= _looks_like_delay(ax1))
    tu = (un0 if rows_are_delays else un1).strip().lower()
    tu = {"µs": "us", "μs": "us"}.get(tu, tu)
    time_unit = tu if tu in TIME_FACTORS else "ps"
    big = np.nanmax(np.abs(M))
    signal_unit = "OD" if big < 0.5 else "mOD"
    notes = [f".ufs version “{version}”. Axes: “{lab0}” ({un0}) × “{lab1}” ({un1}); data “{dlabel}”."]
    if version.strip() != "Version2":
        notes.append(f"This .ufs version (“{version}”) hasn’t been checked yet; compare the preview with Surface Xplorer.")
    done = [x for x in ("Background subtracted", "Chirp corrected", "cropped") if x.lower() in meta_txt.lower()]
    if done:
        notes.append("Surface Xplorer already applied: " + ", ".join(d.lower() for d in done) + ".")
    meta = {"ufs_version": version, "ufs_metadata": meta_txt[:20000]}
    return ImportResult("Surface Xplorer .ufs", ax0, ax1, M, rows_are_delays, time_unit, signal_unit,
                        "nm", notes, f"{lab0} [{un0}] × {lab1} [{un1}]", version.strip() != "Version2", meta)


def read_harpia_raw(path: str) -> ImportResult:
    """HARPIA experiment file with individual scans: per scan a background block and, for every delay,
    the pump power and four spectra (sample pumped, reference pumped, sample unpumped, reference unpumped).
    ΔOD = -1000·log10[(Sp−Bp)/(Su−Bu)] per scan (divided by the reference ratio when a reference was recorded);
    the dataset is the mean over scans, and the scans are kept for the scan comparison."""
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    head = lines[0] if lines else ""
    w = None
    for l in lines[:10]:
        if l.startswith("Wavelength:"):
            w = np.array(l.split(":", 1)[1].split(), float)
    if w is None:
        raise ValueError("No wavelength line was found in this HARPIA file.")
    rx = re.compile(r"(Background|Measurement), scan (\d+), Delay\s+(\S+)")
    bg, meas = {}, {}
    i = 0
    while i < len(lines):
        m = rx.match(lines[i])
        if not m:
            i += 1
            continue
        kind, scan, delay = m.group(1), int(m.group(2)), float(m.group(3))
        pump = float(lines[i + 1].split("=")[1]) if lines[i + 1].startswith("Pump=") else np.nan
        off = 2 if lines[i + 1].startswith("Pump=") else 1
        rows = [np.array(lines[i + off + k].split(), float) for k in range(4)]
        if kind == "Background":
            bg[scan] = rows
        else:
            meas.setdefault(scan, []).append((delay, pump, rows))
        i += off + 4
    if not meas:
        raise ValueError("No measurement blocks were found in this HARPIA file.")
    scans = sorted(meas)
    # canonical delay grid: the scan with the most delays; a scan is complete only if it has exactly those delays
    ref_scan = max(scans, key=lambda s: len(meas[s]))
    t = np.array([d for d, _, _ in meas[ref_scan]])
    tol = max(1e-6, 1e-4 * float(np.median(np.abs(np.diff(t))))) if t.size > 1 else 1e-6
    complete = [s for s in scans if len(meas[s]) == t.size and np.allclose([d for d, _, _ in meas[s]], t, atol=tol)]
    incomplete = [s for s in scans if s not in complete]
    n_d = t.size
    D, P = [], []
    referenced = any(np.any(r[1] != 0) for _, _, r in meas[complete[0]][:3])
    for s in complete:
        b = bg.get(s, bg.get(min(bg), [np.zeros_like(w)] * 4)) if bg else [np.zeros_like(w)] * 4
        rows = []
        for d, pw, (sp, rp, su, ru) in meas[s][:n_d]:
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = (sp - b[0]) / (su - b[2])
                if referenced:
                    ratio = ratio / ((rp - b[1]) / (ru - b[3]))
                rows.append(-1000 * np.log10(ratio))
        D.append(np.array(rows))
        P.append(np.array([pw for _, pw, _ in meas[s][:n_d]]))
    D = np.array(D)
    D[~np.isfinite(D)] = np.nan            # invalid log ratios are missing data, not zero signal
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        mean = np.nanmean(D, axis=0)
    notes = [f"{len(complete)} scans of {n_d} delays × {w.size} wavelengths, averaged into one dataset. "
             "The individual scans are kept for Analysis ▸ Compare scans.",
             "Header: " + head.strip().rstrip(",")]
    if incomplete:
        notes.append(f"Scan{'s' if len(incomplete) > 1 else ''} {', '.join(str(x) for x in incomplete)} "
                     f"{'do' if len(incomplete) > 1 else 'does'} not contain the full set of {n_d} delays and "
                     f"{'were' if len(incomplete) > 1 else 'was'} left out.")
    nbad = int(np.isnan(D).sum())
    if nbad:
        notes.append(f"{nbad} cells had no valid intensity ratio in a scan and are treated as missing (not zero).")
    r = ImportResult("HARPIA experiment file (individual scans)", t, w, mean, True, "ps", "mOD", "nm", notes,
                     "\n".join(lines[:3]), False, {"harpia_header": head.strip(), "n_scans": len(complete)})
    r.scans, r.scan_pump = D, np.array(P)
    return r


def read_any(path: str) -> ImportResult:
    if path.lower().endswith(".ufs"):
        return read_ufs(path)
    with open(path, "rb") as f:
        chunk = f.read(4096)
    if b"\x00" in chunk:
        try:
            return read_ufs(path)
        except Exception:
            raise ValueError("This looks like a binary file, but not a readable .ufs file.")
    first = chunk.decode("latin-1", "replace").lstrip()
    if first.startswith(("Pump-probe", "Pump probe", "Fluorescence")) and "Background, scan" in open(path, errors="replace").read(200000):
        return read_harpia_raw(path)
    return read_text(path)


# ---------------------------------------------------------------- export
EXPORT_TAG = "# TA Workbench matrix export"


def write_matrix_csv(path: str, ds: Dataset):
    sig = ds.meta.get("signal", "dA")
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(f"{EXPORT_TAG}; format 1; signal: {'dTT_percent' if sig == 'dTT' else 'dA_mOD'}; delay: ps; "
                f"spectral: {ds.spec_unit}\n")
        if isinstance(ds.meta.get("chirp_calibration"), dict):
            record = ds.meta["chirp_calibration"]
            f.write("# chirp_calibration: " + json.dumps({"source": str(record.get("source", "unspecified")),
                    "reference": str(record.get("reference", ""))}, ensure_ascii=True) + "\n")
        f.write("delay_ps\\" + ds.spec_unit + "," + ",".join(f"{x:.6g}" for x in ds.w) + "\n")
        for ti, row, ok in zip(ds.t, ds.D, ds.valid):
            f.write(f"{ti:.6g}," + ",".join(f"{x:.6g}" if o else "" for x, o in zip(row, ok)) + "\n")


def write_columns_csv(path: str, header, cols):
    n = max(len(c) for c in cols)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for i in range(n):
            f.write(",".join(f"{c[i]:.7g}" if i < len(c) and np.isfinite(c[i]) else "" for c in cols) + "\n")


def base_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]



def setup_info(ds):
    """Measurement settings stated in a file’s own metadata (Surface Xplorer and similar text headers):
    pump wavelength (nm), cuvette length (mm), sample name and date. Only values the file states explicitly are
    returned; nothing is guessed."""
    texts = []

    def collect(v, depth=0):
        if depth > 4:
            return
        if isinstance(v, str):
            texts.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                collect(x, depth + 1)
        elif isinstance(v, dict):
            for x in v.values():
                collect(x, depth + 1)
    collect(getattr(ds, "meta", {}) or {})
    txt = "\n".join(texts)
    info = {}
    m = re.search(r"pump\s*wavelength\s*\(nm\)\s*[:=]\s*([0-9]*\.?[0-9]+)", txt, re.I)
    if m:
        v = float(m.group(1))
        if 150 <= v <= 20000:
            info["pump_nm"] = v
    m = re.search(r"cuvette\s*length\s*\(mm\)\s*[:=]\s*([0-9]*\.?[0-9]+)", txt, re.I)
    if m:
        info["cuvette_mm"] = float(m.group(1))
    m = re.search(r"(?:^|[\n'\"])\s*Sample\s*:\s*([^\n'\";]+)", txt)
    if m and m.group(1).strip():
        info["sample"] = m.group(1).strip()[:60]
    m = re.search(r"Date\s*:\s*([A-Za-z]+ \d{1,2}, \d{4})", txt)
    if m:
        info["date"] = m.group(1)
    return info
