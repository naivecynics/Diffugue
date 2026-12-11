"""Partwise MusicXML interchange. Internal time coordinates are exact quarter notes."""
import copy
import io
import math
import re
from fractions import Fraction as F
from pathlib import Path
from xml.etree import ElementTree as E
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from .score import BAR, METER_PREFIX, parse, scan_events
from .xml_notation import apply_notation

EXTENSIONS = {".xml", ".musicxml", ".mxl"}
MAX_XML = 40 * 1024 * 1024
MAJOR = "Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split()
MINOR = "Ab Eb Bb F C G D A E B F# C# G# D# A#".split()


def xml(data):
    if len(data) > MAX_XML or b'<!ENTITY' in data.upper().replace(b'\0', b''):
        raise ValueError("Oversized XML or unsupported entity declarations.")
    return E.fromstring(data)


def read_root(path):
    try:
        if path.stat().st_size > MAX_XML:
            raise ValueError("Score exceeds the 40 MiB file limit.")
        if path.suffix.lower() == ".mxl":
            with ZipFile(path) as z:
                def member(name):
                    if z.getinfo(name).file_size > MAX_XML:
                        raise ValueError("MusicXML archive member exceeds 40 MiB.")
                    return z.read(name)
                manifest = xml(member("META-INF/container.xml"))
                entry = manifest.find(".//{*}rootfile")
                if entry is None:
                    raise ValueError("MXL has no root score.")
                root = xml(member(entry.attrib["full-path"]))
        else:
            root = xml(path.read_bytes())
    except (BadZipFile, E.ParseError, KeyError, RuntimeError) as exc:
        raise ValueError(f"Cannot open MusicXML score: {exc}") from exc
    if root.tag != "score-partwise":
        raise ValueError("Expected unnamespaced score-partwise MusicXML.")
    return root


def key_alter(step, fifths):
    return int(step in "FCGDAEB"[:max(0, fifths)]) - int(step in "BEADGCF"[:max(0, -fifths)])


def abc_length(q):
    n = q * 2   # L:1/8
    return "" if n == 1 else "/" if n == F(1, 2) else str(n)


def field(s):
    return " ".join(s.split()).replace('"', "'")


def read_score(path, *, percussion_context=False):
    if path.suffix.lower() not in EXTENSIONS:
        return parse(path.read_bytes().decode("utf-8"))
    root = read_root(path)
    parts = root.findall("part")
    if not parts or not parts[0].findall("measure"):
        raise ValueError("MusicXML contains no measures.")
    count = len(parts[0].findall("measure"))
    meter = parts[0].find("measure/attributes/time")
    if meter is None:
        raise ValueError("MusicXML needs an initial time signature.")
    beats, unit = meter.findtext("beats"), meter.findtext("beat-type")
    full = 4 * F(int(beats), int(unit))
    fifths = int(parts[0].findtext("measure/attributes/key/fifths", "0"))
    if abs(fifths) > 7:
        raise ValueError("Unsupported key signature.")
    minor = parts[0].findtext("measure/attributes/key/mode") == "minor"
    key = (MINOR if minor else MAJOR)[7 + fifths] + ("m" if minor else "")
    header = ["X:1", "L:1/8", f"M:{beats}/{unit}"]
    if (q := next((x.get("tempo") for x in parts[0].find("measure").iter("sound") if x.get("tempo")), None)):
        header.append("Q:1/4=" + q)
    header.append("K:" + key)
    names = {x.get("id"): field(x.findtext("part-name") or "Part") for x in root.findall("part-list/score-part")}
    lines, mapping, divisions, widths, groups = [], {}, {}, [F(0)] * count, []
    changes, endings = {}, {}
    drum_numbers = {el.get("id"): int(el.findtext("midi-unpitched")) - 1
                    for el in root.findall("part-list/score-part/midi-instrument")
                    if percussion_context and (el.findtext("midi-unpitched") or "").isdigit()}
    fixed_lanes = set()
    for pi, part in enumerate(parts):
        measures = part.findall("measure")
        if len(measures) != count:
            raise ValueError("All parts must have the same number of written measures.")
        lanes, div = {}, 1
        clefs = {}
        for c in measures[0].findall("attributes/clef"):
            clefs[c.get("number","1")] = {"F":"bass","C":"alto","G":"treble"}.get(c.findtext("sign"),"treble")
        for i, m in enumerate(measures):
            pos = high = F(0)
            chord_lane = None
            timed = False
            if any(b.get("location","right")=="right" and b.findtext("bar-style")=="light-light" for b in m.findall("barline")):
                endings[pi,i] = "||"
            for n in m:
                if n.tag == "attributes":
                    if n.find("divisions") is not None:
                        div = int(n.findtext("divisions"))
                    for ts in n.findall("time"):
                        sig = f"{ts.findtext('beats')}/{ts.findtext('beat-type')}"
                        if timed or len(ts.findall("beats")) != 1 or not re.fullmatch(r"[1-9]\d*/[1-9]\d*",sig):
                            raise ValueError("Only simple time signatures at measure boundaries are supported.")
                        if changes.setdefault(i,sig) != sig:
                            raise ValueError(f"Conflicting time signatures at bar {i+1}.")
                if div <= 0:
                    raise ValueError("Invalid MusicXML divisions.")
                if n.tag not in ("note","backup","forward") or n.find("grace") is not None:
                    continue
                if not timed:
                    divisions[pi,i] = div
                timed = True
                length = F(int(n.findtext("duration") or 0), div)
                if length <= 0:
                    raise ValueError("Missing or invalid MusicXML duration.")
                if n.tag != "note":
                    pos += length if n.tag == "forward" else -length
                    if pos < 0:
                        raise ValueError("MusicXML backup precedes the measure.")
                else:
                    lane = (n.findtext("staff","1"), n.findtext("voice","1"))
                    if n.find("chord") is not None and chord_lane is not None:
                        lane = chord_lane  # Follow the principal note, including cross-staff chords.
                    storage = lanes.setdefault(lane, {}).setdefault(i, [])
                    p = n.find("pitch")
                    pitch = None
                    if p is not None:
                        alter = F(p.findtext("alter","0"))
                        if alter.denominator != 1 or abs(alter)>2:
                            raise ValueError("Microtonal MusicXML is unsupported.")
                        pitch = (p.findtext("step"), int(p.findtext("octave")), int(alter))
                    elif percussion_context and n.find("unpitched") is not None:
                        iid = n.find("instrument")
                        gm = drum_numbers.get(iid.get("id") if iid is not None else None, -1)
                        if not 0 <= gm <= 127:
                            raise ValueError("Unpitched note has no valid MusicXML MIDI drum mapping.")
                        step, alt = (("C",0),("C",1),("D",0),("D",1),("E",0),("F",0),
                                     ("F",1),("G",0),("G",1),("A",0),("A",1),("B",0))[gm % 12]
                        pitch = (step, gm // 12 - 1, alt)
                        fixed_lanes.add((pi,*lane))
                    elif n.find("rest") is None:
                        raise ValueError("Unpitched percussion is not supported.")
                    tie = any(t.get("type") == "start" for t in n.findall("tie"))
                    if n.find("chord") is not None:
                        if not storage or storage[-1][1] != length or pitch is None:
                            raise ValueError("Unsupported staggered MusicXML chord.")
                        storage[-1][2].append(pitch)
                    else:
                        event = (pos, length, [pitch], tie)
                        storage.append(event); chord_lane = lane; pos += length
                high = max(high,pos)
            widths[i] = max(widths[i], high)
            divisions.setdefault((pi,i),div)
        ids = []
        for (staff,voice), events in sorted(lanes.items()):
            v = str(len(mapping)+1); mapping[v] = (pi,staff,voice); ids.append(v)
            header.append(f'V:{v} {clefs.get(staff,"treble")} nm="{names.get(part.get("id"),"Part")}"')
            lines.append((v,events))
        groups.append(" ".join(ids))
    header.insert(1,"%%score "+" ".join(groups))
    music = []
    meters = []
    for i in range(count):
        meters.append(changes.get(i,meters[-1] if meters else f"{beats}/{unit}"))
    for v,events in lines:
        cells = []
        for i in range(count):
            pos, acc, pieces = F(0), {}, []
            for start, length, pitches, tied in sorted(events.get(i,[]),key=lambda e:e[0]):
                if start<pos:
                    raise ValueError("Overlapping notes in one MusicXML voice.")
                if start>pos:
                    pieces.append("x"+abc_length(start-pos))
                chord = []
                for pitch in pitches:
                    if pitch is None:
                        chord.append("z");continue
                    step, octv, alt = pitch
                    prev = acc.get((step,octv),key_alter(step,fifths))
                    prefix = "" if alt==prev else ("^"*alt or "_"*(-alt) or "=")
                    acc[step,octv] = alt
                    chord.append(prefix+(step.lower()+"'"*(octv-5) if octv>=5 else step+","*(4-octv)))
                token = chord[0] if len(chord)==1 else "["+"".join(chord)+"]"
                pieces.append((" " if pieces and start.denominator==1 else "")+token+abc_length(length)+("-" if tied else ""))
                pos = start+length
            width = widths[i] or 4*F(meters[i])
            if pos < width:
                pieces.append("x"+abc_length(width-pos))
            prefix = f"[M:{meters[i]}]" if i and meters[i]!=meters[i-1] else ""
            cells.append(prefix+"".join(pieces)+endings.get((mapping[v][0],i),"|]" if i==count-1 else "|"))
        music.append(f"[V:{v}]"+ "".join(cells))
    score = parse("\n".join(header+music)+"\n")
    fixed = {v for v, lane in mapping.items() if lane in fixed_lanes}
    score = apply_notation(root, score, fifths, fixed, abc_events)
    score.xml_source = (root,mapping,divisions)
    score.fixed_voices = fixed
    score.measure_units = [2*(w or 4*F(meters[i])) for i,w in enumerate(widths)]
    return score


def sub(node, tag, value):
    child=E.SubElement(node,tag); child.text=str(value)
    return child


# MusicXML uses one-based GM programs. Keep the printed label independent
# of playback, e.g. "Violino II." is another violin, not a different patch.
_TIMBRES = {
    "violin": ("strings.violin", 41),
    "viola": ("strings.viola", 42),
    "cello": ("strings.cello", 43),
    "double bass": ("strings.contrabass", 44),
    "bass": ("pluck.bass.electric", 34),
    "organ": ("keyboard.organ.drawbar", 17),
    "melodica": ("wind.reed.melodica", 23),  # harmonica is the nearest GM patch
    "piano": ("keyboard.piano", 1),
    "flute": ("wind.flutes.flute", 74),
    "clarinet": ("wind.reed.clarinet", 72),
    "oboe": ("wind.reed.oboe", 69),
    "bassoon": ("wind.reed.bassoon", 71),
    "trumpet": ("brass.trumpet", 57),
    "trombone": ("brass.trombone", 58),
}
_ALIASES = {"violino": "violin", "vln": "violin", "vla": "viola",
            "violoncello": "cello", "vc": "cello", "contrabass": "double bass"}


def declare_part(catalog, pid, label, used):
    decl = E.SubElement(catalog, "score-part", id=pid)
    sub(decl, "part-name", label)
    name = re.sub(r"\s+(?:[ivx]+|\d+)$", "", label.casefold().strip().rstrip(".")).rstrip(".")
    name = _ALIASES.get(name, name)
    if name not in _TIMBRES:
        return  # Unknown/custom label: let the notation app choose.
    sound, program = _TIMBRES[name]
    iid = pid + "-I1"
    while iid in used:
        iid += "x"
    used.add(iid)
    inst = E.SubElement(decl, "score-instrument", id=iid)
    sub(inst, "instrument-name", name.capitalize())
    sub(inst, "instrument-sound", sound)
    sub(E.SubElement(decl, "midi-instrument", id=iid), "midi-program", program)


def abc_events(body, fifths, unit):
    acc, events = {}, []
    for event in scan_events(body):
        if event is None:
            if events:
                events[-1][2] = True
            continue
        m, _, units = event
        raw = body[m.start():m.start(1)]
        length = units * unit
        pitches=[]
        for a,step,mark in re.findall(r"([=^_]*)([A-Ga-g])([,']*)",raw):
            octv=4+int(step.islower())+mark.count("'")-mark.count(",")
            k=(step.upper(),octv)
            alt=a.count("^")-a.count("_") if a else acc.get(k,key_alter(k[0],fifths))
            pitches.append((*k,alt));acc[k]=alt
        events.append([pitches,length,False,raw=="x"])
    return events


def note_nodes(events, div, staff, voice, pending):
    nodes=[]
    types = {F(8):"breve",F(4):"whole",F(2):"half",F(1):"quarter",F(1,2):"eighth",
             F(1,4):"16th",F(1,8):"32nd",F(1,16):"64th",F(1,32):"128th"}
    for pitches,q,tie,invisible in events:
        coming=set()
        for j,pitch in enumerate(pitches or [None]):
            n=E.Element("note", {"print-object":"no"} if invisible else {})
            if j:E.SubElement(n,"chord")
            if pitch:
                step,octv,alt=pitch
                p=E.SubElement(n,"pitch");sub(p,"step",step)
                if alt:sub(p,"alter",alt)
                sub(p,"octave",octv)
            else:E.SubElement(n,"rest")
            sub(n,"duration",int(q*div))
            ties=(["stop"] if pitch and pitch in pending else [])+(["start"] if pitch and tie else [])
            for role in ties:E.SubElement(n,"tie",type=role)
            if pitch and tie:coming.add(pitch)
            sub(n,"voice",voice)
            for scale,dots in [(F(1),0),(F(3,2),1),(F(7,4),2)]:
                if q/scale in types:
                    sub(n,"type",types[q/scale])
                    for _ in range(dots):E.SubElement(n,"dot")
                    break
            else:
                nominal=min(types,key=lambda value:abs(value-q))
                sub(n,"type",types[nominal])
                ratio=nominal/q
                mod=E.SubElement(n,"time-modification")
                sub(mod,"actual-notes",ratio.numerator);sub(mod,"normal-notes",ratio.denominator)
            if staff:sub(n,"staff",staff)
            if ties:
                notation=E.SubElement(n,"notations")
                for role in ties:E.SubElement(notation,"tied",type=role)
            nodes.append(n)
        pending.clear();pending.update(coming)
    return nodes


def score_xml(original, abc, selection):
    score=parse(abc)
    fields=dict(re.findall(r"^([MKLT]):([^\n]+)",score.header,re.M))
    unit=4*F(fields["L"].strip())
    key=fields["K"].split()[0]
    minor=key.lower().endswith(("m","min"))
    tonic=re.sub(r"(?i)(?:min|maj|m)$","",key)
    keys=MINOR if minor else MAJOR
    if tonic not in keys:
        raise ValueError(f"Unsupported ABC key {key!r} for XML output.")
    fifths=keys.index(tonic)-7
    source=getattr(original,"xml_source",None)
    if source:
        xmlroot,mapping,divs=source
        root=copy.deepcopy(xmlroot)
        mapping=dict(mapping)
        used={el.get("id") for el in root.iter() if el.get("id")}
        for v in score.voices:
            if v in mapping:continue
            pid="Diffugue"+v
            while pid in used:pid+="x"
            used.add(pid)
            mapping[v]=(len(root.findall("part")),None,"1")
            declare_part(root.find("part-list"),pid,score.voices[v],used)
            E.SubElement(root,"part",id=pid)
    else:
        root=E.Element("score-partwise",version="4.0")
        if "T" in fields:sub(E.SubElement(root,"work"),"work-title",fields["T"])
        catalog=E.SubElement(root,"part-list");mapping={};divs={};used=set()
        for pi,(v,name) in enumerate(score.voices.items()):
            pid=f"P{pi+1}";mapping[v]=(pi,None,"1")
            declare_part(catalog,pid,name,used)
            E.SubElement(root,"part",id=pid)
    parts=root.findall("part");keep=selection.get("after",len(score.rows))
    if source and "after" in selection:
        for part in parts:
            for m in part.findall("measure")[keep:]:part.remove(m)
            last=part.findall("measure")[-1]
            for b in last.findall('barline'):
                if b.get("location","right")=="right" and b.findtext("bar-style")=="light-heavy":
                    last.remove(b)
    targets=set(selection.get("cells",[])) if source else set()
    pending={v:set() for v in mapping}
    for pi,part in enumerate(parts):
        originals=part.findall("measure")
        voices=[v for v,(p,_,_) in mapping.items() if p==pi]
        for i,row in enumerate(score.rows):
            new=i>=len(originals)
            active=[v for v in voices if new or (v,i+1) in targets]
            if not active:
                for v in voices:pending[v].clear()
                continue
            for v in voices:
                if v not in active:pending[v].clear()
            m=E.SubElement(part,"measure",number=str(i+1)) if new else originals[i]
            base=divs.get((pi,min(i,keep-1)),1)
            seq={v:abc_events(METER_PREFIX.sub("",BAR.split(row[v])[0],count=1),fifths,unit) for v in active}
            div=math.lcm(base,*(q.denominator for es in seq.values() for _,q,_,_ in es))
            if div>2**30:raise ValueError("Generated note duration needs excessive XML divisions.")
            keys={mapping[v][1:] for v in active}
            replace_stream = False
            if not new:
                remove=[];lane=None
                for j,n in enumerate(m):
                    if n.tag!="note":continue
                    if n.find("chord") is None:
                        lane=(n.findtext("staff","1"),n.findtext("voice","1"))
                    if lane in keys:remove.append((j,n))
                # A contiguous, fully replaced note stream needs no ghost forwards.
                # Some notation readers engrave those as an extra layer of rests.
                if remove:
                    replace_stream = (len(remove) == len(m.findall("note"))
                                      and not any(n.tag in ("backup","forward") for n in m)
                                      and all(n.tag == "note" for n in list(m)[remove[0][0]:remove[-1][0]+1]))
                for j,n in reversed(remove):
                    m.remove(n)
                    if not replace_stream and n.find("chord") is None and n.find("grace") is None:
                        f=E.Element("forward");sub(f,"duration",n.findtext("duration"));m.insert(j,f)
            # Place generated lanes before the old timed stream, leaving its cursor unchanged.
            idx=next((j for j,n in enumerate(m) if n.tag not in ("print","attributes","direction","sound","barline")),len(m))
            idx=min(idx,next((j for j,n in enumerate(m) if n.tag=="barline" and n.get("location","right")=="right"),len(m)))
            if replace_stream:idx=remove[0][0]
            block=[];attr=E.Element("attributes");sub(attr,"divisions",div)
            if new or div!=base:block.append(attr)
            fresh_part=not source or not originals
            if fresh_part and i and score.meters[i]!=score.meters[i-1]:
                beats,denom=score.meters[i].split("/")
                time=E.SubElement(attr,"time");sub(time,"beats",beats);sub(time,"beat-type",denom)
            if fresh_part and i==0:
                keysig=E.SubElement(attr,"key")
                sub(keysig,"fifths",fifths);sub(keysig,"mode","minor" if minor else "major")
                beats,denom={"C":"4/4","C|":"2/2"}.get(fields["M"],fields["M"]).split("/")
                time=E.SubElement(attr,"time");sub(time,"beats",beats);sub(time,"beat-type",denom)
                decl=next(l for l in score.header.splitlines() if re.match(r"^V:"+re.escape(voices[0])+r"(?:\s|$)",l))
                sign,line=("F",4) if "bass" in decl else ("C",3) if "alto" in decl else ("G",2)
                clef=E.SubElement(attr,"clef");sub(clef,"sign",sign);sub(clef,"line",line)
                qmark=re.search(r"^Q:(\d+/\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$",score.header,re.M)
                if qmark:block.append(E.Element("sound",tempo=str(float(4*F(qmark[1])*F(qmark[2])))))
            for j,v in enumerate(active):
                _,staff,voice=mapping[v]
                block.extend(note_nodes(seq[v],div,staff,voice,pending[v]))
                if j+1<len(active) or (not new and not replace_stream):
                    back=E.Element("backup");sub(back,"duration",int(sum(e[1] for e in seq[v])*div));block.append(back)
            if not new and div!=base:
                restore=E.Element("attributes");sub(restore,"divisions",base);block.append(restore)
            for j,node in enumerate(block):m.insert(idx+j,node)
            if not source and row[voices[0]].endswith("||"):
                sub(E.SubElement(m,"barline",location="right"),"bar-style","light-light")
    # Keep source indices stable during note editing. Move only newly created
    # XML parts, and move their catalog entries with them, after writing notes.
    catalog=root.find("part-list")
    added=getattr(original,"new_voices",set())
    order=list(score.voices)
    for i,v in enumerate(order):
        if v not in added:continue
        part=parts[mapping[v][0]]
        decl=next(d for d in catalog.findall("score-part") if d.get("id")==part.get("id"))
        anchor=next((w for w in order[i+1:] if w not in added),None)
        if source and anchor is not None:
            before=parts[mapping[anchor][0]]
            before_decl=next(d for d in catalog.findall("score-part") if d.get("id")==before.get("id"))
            root.remove(part);root.insert(list(root).index(before),part)
            catalog.remove(decl);catalog.insert(list(catalog).index(before_decl),decl)
    return E.tostring(root,encoding="utf-8",xml_declaration=True)


def pack(data,suffix):
    if suffix!=".mxl":return data
    out=io.BytesIO()
    with ZipFile(out,"w") as z:
        z.writestr("mimetype","application/vnd.recordare.musicxml")
        z.writestr("META-INF/container.xml",'<container><rootfiles><rootfile full-path="score.musicxml" media-type="application/vnd.recordare.musicxml+xml"/></rootfiles></container>',compress_type=ZIP_DEFLATED)
        z.writestr("score.musicxml",data,compress_type=ZIP_DEFLATED)
    return out.getvalue()
