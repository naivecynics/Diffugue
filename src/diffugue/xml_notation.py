"""Adapt xml2abc's printed voices to Diffugue's rectangular, editable score."""
import re
import subprocess
import sys
import warnings
from pathlib import Path
from xml.etree import ElementTree as ET

from .score import METER_PREFIX, parse

CONVERTER = Path(__file__).with_name("vendor") / "xml2abc.py"
PRINTED_BAR = re.compile(r"^(.*?)\s*(:?\|[|:\]]*|::)(?:\d+(?:[-,]\d+)*)?\s*%\s*(\d+)\s*$")


def printed_score(root):
    # Pass the already-validated XML tree, not an arbitrary member of an MXL.
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-W", "ignore::SyntaxWarning",
             str(CONVERTER), "-i", "-d", "8", "-b", "1", "-x"],
            input=ET.tostring(root, encoding="utf-8"), capture_output=True, timeout=45,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("xml2abc conversion timed out.") from exc
    lines = p.stdout.decode("utf-8").splitlines()
    if p.returncode or not any(line.startswith("X:") for line in lines):
        reason = p.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise ValueError(f"xml2abc could not convert the score: {reason}")
    voices, bars, credits = {}, {}, []
    layout = None
    current = None
    for line in lines:
        line = line.strip()
        if not voices and line.startswith(("T:", "C:", "Z:")):
            credits.append(line)
        elif line.startswith("%%score "):
            layout = line
        elif (decl := re.fullmatch(r"V:(\d+)\s+(.+)", line)):
            voices[decl[1]] = decl[2]
        elif (switch := re.fullmatch(r"V:(\d+)", line)):
            current = switch[1]
        elif current and not line.startswith(("w:", "%")) and (m := PRINTED_BAR.fullmatch(line)):
            bars[current, int(m[3])-1] = m[1].strip()
    return voices, bars, layout, credits


def apply_notation(root, base, fifths, fixed, events):
    """Keep converter spelling only when its notes match the mapped XML lane."""
    decls, bars, layout, credits = printed_score(root)
    header = base.header
    if list(decls) != list(base.voices):
        # Different lane numbering cannot safely be spliced into original XML.
        warnings.warn("xml2abc lane numbering differs; using the explicit XML note spelling.", stacklevel=2)
        return base
    if credits:
        header = header.replace("X:1\n", "X:1\n" + "\n".join(credits) + "\n", 1)
    if layout and re.findall(r"\d+", layout) == list(base.voices):
        header = re.sub(r"^%%score .*?$", lambda _: layout, header, flags=re.M)
    rows = [row.copy() for row in base.rows]
    for (v, i), body in bars.items():
        if v not in base.voices or v in fixed or not 0 <= i < len(rows):
            continue
        start, end = base.spans[i, v]
        original = base.source[start:end]
        # Keep structural fields and barlines from the editable score. Lyrics
        # and layout-only markup aren't model inputs. Never accept a new key,
        # an alternate ending, or a quoted '|' as an extra physical bar.
        body = METER_PREFIX.sub("", body, count=1)
        if "|" in body or "[V:" in body:
            continue
        try:
            if events(body, fifths, 1) != events(original, fifths, 1):
                continue
        except ValueError:
            continue  # e.g. a broken rhythm outside the editable ABC subset
        cell = rows[i][v]
        prefix = METER_PREFIX.match(cell)
        offset = prefix.end() if prefix else 0
        rows[i][v] = cell[:offset] + body + cell[offset+len(original):]
    base.header = header
    return parse(base.render(rows))
