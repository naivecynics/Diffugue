"""Lossless editing of a deliberately small, rectangular ABC interchange format."""

import re
from dataclasses import dataclass
from fractions import Fraction

BAR = re.compile(r":\||\|\]|\|:|\|\||\|")
VOICE = re.compile(r"\[V:([\w-]+)\]")
NOTE = r"[\^_=]*[A-Ga-g][,']*"
EVENT = re.compile(r"(?:\[(?:" + NOTE + r")+\]|" + NOTE + r"|[zx])(\d*(?:/+[\d]*)?)")
TRIPLET = re.compile(r"\(3(?!\d)(?::(\d*)(?::(\d+))?)?")
METER_PREFIX = re.compile(r"\s*\[M:([1-9]\d*/[1-9]\d*)\]\s*")


def scan_events(body):
    """Yield (regex match, tuplet factor, L units); None marks a tie."""
    i, seen = 0, False
    left, scale = 0, Fraction(1)
    while i < len(body):
        c = body[i]
        if c == "(" and body[i + 1:i + 2].isdigit():
            group = TRIPLET.match(body, i)
            if not group or left:
                raise ValueError("Unsupported or nested tuplet.")
            q, r = group.groups()
            left, scale = int(r or 3), Fraction(int(q or 2), 3)
            if left < 1 or scale <= 0:
                raise ValueError("Invalid triplet ratio or event count.")
            i = group.end()
        elif c == "-":
            yield None
            i += 1
        elif c.isspace() or c in "().":
            i += 1
        elif c in '!"':
            end = body.find(c, i + 1)
            if end < 0:
                raise ValueError("Unclosed decoration or annotation.")
            i = end + 1
        else:
            m = EVENT.match(body, i)
            if not m:
                raise ValueError(f"Unsupported ABC at {body[i : i + 12]!r}.")
            val = m[1]
            if "/" in val:
                num, denom = val.split("/", 1)
                if "/" in denom and denom.strip("/"):
                    raise ValueError("Unsupported note length.")
                divisor = int(denom) if denom.isdigit() else 2 ** (1 + len(denom))
                if not divisor:
                    raise ValueError("Zero note-length denominator.")
                length = Fraction(int(num or 1), divisor)
            else:
                length = int(val or 1)
            if length <= 0:
                raise ValueError("Non-positive event duration.")
            seen = True
            factor = scale if left else Fraction(1)
            yield m, factor, length * factor
            if left:
                left -= 1
            i = m.end()
    if left:
        raise ValueError(f"Incomplete triplet: missing {left} timed event(s).")
    if not seen:
        raise ValueError("No timed events.")


def duration(body):
    return sum((event[2] for event in scan_events(body) if event is not None), Fraction(0))


@dataclass
class Score:
    header: str
    voices: dict
    rows: list
    source: str
    spans: dict
    expected: Fraction
    meters: tuple = ()
    nominal_units: tuple = ()

    def target_units(self, i, after=None):
        if after is not None:
            return self.nominal_units[after - 1] if self.nominal_units else self.expected
        return getattr(self, "measure_units", self.nominal_units)[i] if self.meters else self.expected

    def data(self):
        return dict(header=self.header, voices=self.voices, rows=self.rows, full=True)

    def interleaved(self):
        return (
            self.header.rstrip()
            + "\n"
            + "".join(
                f"[r:{len(self.rows) - 1 - i}]"
                + "".join(f"[V:{v}]{row[v]}" for v in self.voices)
                + "\n"
                for i, row in enumerate(self.rows)
            )
        )

    def replace(self, bodies, *, include_barline=False):
        text = self.source
        for a, b, value in sorted(
            ((*self.spans[cell], val) for cell, val in bodies.items()), reverse=True
        ):
            if include_barline:
                b = BAR.match(text, b).end()
            text = text[:a] + value + text[b:]
        return text

    def render(self, rows):
        return (
            self.header.rstrip()
            + "\n"
            + "".join(
                f"[V:{v}]" + "".join(row[v] for row in rows) + "\n" for v in self.voices
            )
        )


def assemble_cells(score, selection, cells):
    """Splice model output verbatim, including absent or malformed predicted barlines."""
    if "cells" in selection:
        return score.replace(cells, include_barline=True)
    after, bars = selection["after"], selection["bars"]
    rows = [row.copy() for row in score.rows[:after]]
    rows[-1] = {v: (s[:-2] + "|" if s.endswith("|]") else s) for v,s in rows[-1].items()}
    for i in range(after, after + bars):
        rows.append({v: cells[i,v] for v in score.voices})
    return score.render(rows)


def _viola_slot(score, layout):
    """Insert above a low string/continuo without breaking a shared staff or brace."""
    low = re.compile(r"\b(cello|violoncello|violoncelli|violone|continuo|contrabass|contrabbasso|double bass|basso|bass)\b", re.I)
    anchor = next((v for v,n in score.voices.items()
                   if low.search(n) and not re.search(r"\bbass (?:clarinet|guitar|drum|trombone)\b",n,re.I)), None)
    if anchor is None or layout is None:return anchor,None
    text=layout.group(0)
    token=re.search(r"(?<![\w-])"+re.escape(anchor)+r"(?![\w-])",text[layout.end(1)-layout.start():])
    if token is None:return None,None
    pos=layout.end(1)-layout.start()+token.start()
    stack=[]
    for m in re.finditer(r"[{}()]",text[:pos]):
        if m[0] in "{(":stack.append(m.start())
        elif stack:stack.pop()
    if stack:
        # A new instrument may precede the group, but never join a shared staff.
        if re.search(r"[\w-]",text[stack[0]:pos]):return None,None
        pos=stack[0]
    return anchor,pos


def with_new_voice(score, instrument):
    """Add independent lanes; rests supply only meter and are masked before inference."""
    name = instrument.strip()
    if not re.fullmatch(r"[\w][\w .'-]{0,47}", name):
        raise ValueError("Use an instrument name of 1–48 letters, digits, spaces or .'-")
    names = ["Kick", "Snare", "Hi-hat"] if name.casefold() == "drums" else [name[:1].upper()+name[1:]]
    first = 1 + max((int(v) for v in score.voices if v.isascii() and v.isdecimal()), default=0)
    ids = [str(first + i) for i in range(len(names))]
    head = score.header
    layout=re.search(r"^(%%(?:score|staves)\b)[^\n%]*",head,re.M)
    anchor,pos=_viola_slot(score,layout) if name.casefold()=="viola" else (None,None)
    if layout:
        old=layout[0]
        if pos is None:
            new=old.rstrip()+" "+" ".join(ids)+" "
        else:
            new=old[:pos]+ids[0]+(" | " if old[:pos].rstrip().endswith("|") else " ")+old[pos:]
        head=head[:layout.start()]+new+head[layout.end():]
    lanes,decls = [],[]
    for v, label in zip(ids, names):
        clef = "alto" if label.casefold()=="viola" else "bass" if label.casefold() in {"bass","bassoon","cello","double bass","tuba"} else "treble"
        decls.append(f'V:{v} {clef} nm="{label}"')
        cells = []
        for i,row in enumerate(score.rows):
            barline = BAR.search(next(iter(row.values())))[0]
            meter = next((m[0] for c in row.values() if (m := METER_PREFIX.match(c))), "")
            cells.append(f"{meter}z{score.target_units(i)}{barline}")
        lanes.append(f"[V:{v}]"+''.join(cells))
    body = score.source[len(score.header):].lstrip("\r\n")
    def insert(text, lines, pattern):
        at = re.search(pattern,text,re.M) if anchor is not None else None
        return (text[:at.start()]+"\n".join(lines)+"\n"+text[at.start():] if at
                else text.rstrip("\r\n")+"\n"+"\n".join(lines))
    ident=re.escape(anchor or "")
    head=insert(head,decls,r"^V:\s*"+ident+r"(?:\s|$)")
    body=insert(body,lanes,r"^\[V:"+ident+r"\]")
    expanded = parse(head+"\n"+body.rstrip("\r\n")+"\n")
    expanded.new_voices = set(ids)
    for attr in ("xml_source","measure_units"):
        if hasattr(score, attr):
            setattr(expanded,attr,getattr(score,attr))
    return expanded, ids


def parse(text):
    """Header V: declarations followed by one or more [V:id] music lines."""
    lines = text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if line.startswith("[V:")), len(lines)
    )
    header = "".join(lines[:start]).rstrip("\r\n")
    voices = {}
    for line in lines[:start]:
        line = line.strip()
        if line and not re.match(r"^(?:[A-Z]:|%)", line):
            raise ValueError("Expected a header field or [V:id] music line.")
        if line.startswith("V:"):
            m = re.fullmatch(r"V:\s*([\w-]+)(?:\s+.*)?", line)
            if not m or m[1] in voices:
                raise ValueError("Invalid or duplicate voice declaration.")
            name = re.search(r'\bnm="([^"]+)"', line)
            voices[m[1]] = name[1] if name else m[1]

    def field(k):
        vals = re.findall(r"^" + k + r":\s*([^\r\n]+)", header, re.M)
        if len(vals) != 1:
            raise ValueError(f"Expected one {k}: header.")
        return vals[0].strip()

    field("X")
    field("K")
    meter = field("M")
    try:
        expected = Fraction({"C": "4/4", "C|": "2/2"}.get(meter, meter)) / Fraction(
            field("L")
        )
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Expected positive, fixed M: and L: fractions.") from exc
    if not voices or expected <= 0:
        raise ValueError("Expected voice declarations and positive meter.")
    cells = {v: [] for v in voices}
    spans = {}
    pos = sum(map(len, lines[:start]))
    for line in lines[start:]:
        music = line.rstrip("\r\n")
        if not music.strip():
            pos += len(line)
            continue
        marker = VOICE.match(music)
        if not marker or marker[1] not in voices:
            raise ValueError("Each music line must start with a declared [V:id].")
        v, a = marker[1], marker.end()
        for bar in BAR.finditer(music, a):
            body = music[a : bar.start()]
            change = METER_PREFIX.match(body)
            prefix_end = change.end() if change else 0
            duration(body[prefix_end:])
            spans[len(cells[v]), v] = pos + a + prefix_end, pos + bar.start()
            cells[v].append(body + bar[0])
            a = bar.end()
        if music[a:].strip():
            raise ValueError("Each cell must end at a barline.")
        pos += len(line)
    n = len(next(iter(cells.values())))
    if not n or any(len(x) != n for x in cells.values()):
        raise ValueError("ABC must contain equally many bars in every voice.")
    rows = [{v: cells[v][i] for v in voices} for i in range(n)]
    meters = []
    active = {"C":"4/4", "C|":"2/2"}.get(meter,meter)
    for i,row in enumerate(rows):
        changes = {m[1] for cell in row.values() if (m := METER_PREFIX.match(cell))}
        if len(changes) > 1:
            raise ValueError(f"Conflicting time signatures at bar {i+1}.")
        if changes: active = changes.pop()
        meters.append(active)
    unit = Fraction(field("L"))
    return Score(
        header,
        voices,
        rows,
        text,
        spans,
        expected,
        tuple(meters),
        tuple(Fraction(m) / unit for m in meters),
    )
