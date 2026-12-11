"""Chirp provenance. A declared reference is recorded, not independently certified."""
from __future__ import annotations

SOURCES = {"solvent_reference": "Reference-based chirp", "sample_estimated": "Sample-estimated chirp (provisional)",
           "sample_manual": "Sample-point chirp (provisional)", "unspecified": "Chirp source unspecified"}


def chirp_status(ds, steps=None):
    record = ds.meta.get("chirp_calibration")
    if steps is not None:
        active = [s for s in steps if s.get("type") == "chirp" and s.get("enabled", True)]
        if active:
            record = active[-1].get("params", {})
    if record is None:
        try:
            from .processing import is_infrared
            infrared = is_infrared(ds)
        except Exception:  # noqa: BLE001
            infrared = False
        if infrared:
            return {"source": "infrared", "reference": "", "label": "Mid-infrared probe: no chirp correction needed",
                    "note": "Infrared probe pulses have practically no chirp, so none is applied; different onsets between "
                            "bands are sample dynamics. Time zero itself still depends on the pump–probe overlap."}
        return {"source": "uncorrected", "reference": "", "label": "No chirp correction recorded",
                "note": "No independent chirp calibration is recorded. This does not establish that chirp is absent. "
                        "Inspect the prompt response; post-response tail fits can be assessed separately."}
    source = record.get("source", "unspecified")
    reference = str(record.get("reference", "")).strip()
    if source not in SOURCES or (source == "solvent_reference" and not reference):
        source = "unspecified"
    note = ("A matching solvent/reference was declared by the user. Verify matching optics and acquisition; "
            "the reference provenance alone is not independent validation."
            if source == "solvent_reference" else
            "This is not an independent solvent calibration. Sample dynamics can shift apparent onsets; "
            "treat prompt/very fast assignments as provisional.")
    return {"source": source, "reference": reference, "label": SOURCES[source], "note": note}
