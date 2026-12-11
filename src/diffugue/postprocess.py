"""Deterministic, export-only repairs. Never used by the decoder or evaluations."""
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

from .canvas import split_bar
from .musicxml import EXTENSIONS, pack, score_xml
from .score import BAR, METER_PREFIX, assemble_cells, duration, scan_events


def length(n):
    return "" if n == 1 else str(n)


def repair_body(body, expected, original=None):
    """Keep a valid prefix; never interpret annotation text as pitches."""
    events = []
    total = Fraction(0)
    parsed_end = 0
    try:
        for event in scan_events(body):
            if event is not None:
                m, factor, units = event
                events.append((m, total, units, factor))
                total += units
                parsed_end = m.end()
    except ValueError:
        complete = False
    else:
        complete = True
    # Preserve all other spelling, ties, tuplets and decorations whenever
    # changing only the final duration is enough.
    if events and complete:
        m, before, _, factor = events[-1]
        if before < expected:
            suffix = length((expected - before) / factor)
            text = body[:m.start(1)] + suffix + body[m.end(1):]
            if duration(text) == expected:
                return text, "resize_last_event"
    if events:
        # Broken tail or overfull bar: keep sounding events up to the boundary.
        # Spell tuplets as exact fractions so a cut group stays valid.
        parts = []
        for m, before, units, _ in events:
            if before >= expected:
                break
            parts.append(body[m.start():m.start(1)] + length(min(units, expected-before)))
        if total < expected:
            parts.append("z" + length(expected-total))
        text = " ".join(parts)
        if duration(text) == expected:
            return text, "salvage_prefix" if parsed_end < len(body) and total <= expected else "fit_events"
    if original is not None and duration(original) == expected:
        return original, "keep_original"
    return "z" + length(expected), "rest_fallback"


def sidecar(path, label, text):
    with NamedTemporaryFile(dir=path.parent, prefix=f"{path.stem}-{label}-", suffix=".abc",
                            mode="w", encoding="utf-8", delete=False) as f:
        f.write(text)
        return f.name


def write_generation(path, score, selection, result, strict=False):
    """Return the actual exit code; raw validity is never promoted to a model success."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")
    meta, raw = result.metrics, result.abc
    meta.update(raw_valid=meta["valid"], repairs=[], output_status="raw")
    text, edits = raw, selection.copy()
    xml_output = path.suffix.lower() in EXTENSIONS
    if not meta["raw_valid"] and not strict:
        meta["draft_abc"] = sidecar(path, "draft", raw)
        cells = result.raw_cells.copy()
        kept = set()
        for issue in meta["issues"]:
            bar, v = issue["bar"], issue["voice"]
            i = bar - 1
            infill = "cells" in selection and v not in getattr(score,"new_voices",())
            expected = score.target_units(i, after=selection.get("after"))
            ref = METER_PREFIX.sub("",split_bar(score.rows[i][v])[0],count=1) if infill else None
            body = result.bodies[i,v]
            predicted = BAR.search(cells[i,v])
            boundary_edit = not predicted or bool(cells[i,v][predicted.end():].strip())
            try:
                already_fits = duration(body) == expected
            except ValueError:
                already_fits = False
            if already_fits:
                action = "repair_barline"
            else:
                body, action = repair_body(body, expected, ref)
            last = selection["after"] + selection["bars"] if "after" in selection else len(score.rows)
            end = predicted[0] if predicted else ("|]" if bar == last else "|")
            cells[i,v] = body + end
            if action == "keep_original":
                kept.add((v,bar))
            meta["repairs"].append(dict(bar=bar,voice=v,action=action,barline_repaired=boundary_edit))
        text = assemble_cells(score, selection, cells)
        if "cells" in edits:
            # Don't re-engrave a retained original measure: keep its XML notes/lyrics too.
            edits["cells"] = [cell for cell in edits["cells"] if cell not in kept]
        meta["output_status"] = "repaired"
    if strict and not meta["raw_valid"] and xml_output:
        meta["draft_abc"] = sidecar(path, "draft", raw)
        meta.update(output_status="draft_only",output=meta["draft_abc"])
        return 2
    payload = text.encode("utf-8")
    if xml_output:
        try:
            payload = pack(score_xml(score, text, edits), path.suffix.lower())
        except (ValueError, ArithmeticError) as exc:
            meta["export_error"] = str(exc)
            if "draft_abc" not in meta:
                meta["draft_abc"] = sidecar(path, "draft", raw)
            meta["usable_abc"] = sidecar(path, "recovered", text) if text != raw else meta["draft_abc"]
            if strict or not getattr(score, "xml_source", None) or "cells" not in edits or getattr(score,"new_voices",None):
                meta.update(output_status="abc_only",output=meta["usable_abc"])
                return 2
            # Last resort for XML infill: return an openable original, explicitly
            # labelled as unchanged, with the generated music retained in ABC.
            payload = pack(ET.tostring(score.xml_source[0],encoding="utf-8",xml_declaration=True),path.suffix.lower())
            meta["output_status"] = "original_score_no_edits"
    with path.open("xb") as f:
        f.write(payload)
    meta["output"] = str(path)
    return 2 if meta["output_status"] == "original_score_no_edits" or (strict and not meta["raw_valid"]) else 0
