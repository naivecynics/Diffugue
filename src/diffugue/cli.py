import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .generation import encode, generate
from .model import load_bundle
from .musicxml import EXTENSIONS, read_score
from .postprocess import write_generation
from .score import with_new_voice
from .training import train


def parser():
    p = argparse.ArgumentParser(prog="diffugue")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("infill", "expand", "encode", "train"):
        s = sub.add_parser(name)
        s.add_argument(
            "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
        )
        s.add_argument("--output", type=Path, required=True)
        if name == "train":
            s.add_argument("--data", required=True)
            s.add_argument("--validation")
            s.add_argument(
                "--exclude", help="UTF-8 file: one relative score path per line"
            )
            s.add_argument("--size", choices=["tiny", "S", "M", "L"])
            s.add_argument("--recipe", choices=["tiny", "base", "cpt"], default="tiny")
            src = s.add_mutually_exclusive_group()
            src.add_argument("--init-from")
            src.add_argument("--resume")
            for flag in ("steps", "stop-after", "batch-size", "accum", "save-every"):
                s.add_argument(
                    "--" + flag,
                    type=positive,
                    default=1000 if flag == "save-every" else None,
                )
            s.add_argument("--seed", type=int, default=42)
        else:
            s.add_argument("--input", metavar="SCORE", type=Path, required=True,
                           help="ABC, MusicXML (.musicxml/.xml), or compressed MXL file.")
            s.add_argument(
                "--model", default="S", help="HF size S/M/L, local release weight file, or training bundle directory"
            )
            if name != "encode":
                s.add_argument("--strict", action="store_true",
                               help="Disable export repairs; retain the raw draft on validation failure.")
                s.add_argument("--demo", action="store_true",
                               help="After saving the score, press Enter to replay raw bar-hop frames.")
                s.add_argument(
                    "--density",
                    choices=["auto", "sparse", "dense"] + (["oracle"] if name == "infill" else []),
                    default=None,
                )
                if name == "infill":
                    s.add_argument("--bars", required=True, help="Existing bars: 4, 4:5 (inclusive), -1 (all), or 6:-1.")
                    s.add_argument("--voice", action="append", metavar="ID[,ID...]",
                                   help="Infill these voices jointly, e.g. --voice 1,2,3. Repeatable; default: all editable voices.")
                else:
                    target = s.add_mutually_exclusive_group(required=True)
                    target.add_argument("--bars", type=positive, metavar="N", help="Append N bars for all voices.")
                    target.add_argument("--add-voice", metavar="INSTRUMENT", help="Add a part across the score; drums adds kick, snare and hi-hat.")
                    s.add_argument("--seed", type=int, help="Replay the new-voice length plan (otherwise a fresh seed).")
                    s.add_argument("--after", type=positive, metavar="BAR", help="With --bars, continue after this prefix.")
            else:
                s.add_argument("--layer", type=int, default=-1)
                s.add_argument("--pool", choices=["mean", "tokens"], default="mean")
    return p


def positive(raw):
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return n


def resolve_canvas(a, parser):
    """Choose the score and mask before loading a checkpoint."""
    fail = parser.error
    if a.command == "expand" and a.after is not None and a.bars is None:
        fail("--after trims the prefix and requires --bars.")
    if a.command == "expand" and a.seed is not None and not a.add_voice:
        fail("--seed controls length planning for --add-voice only.")
    score = read_score(a.input, percussion_context=a.command == "infill")

    if a.command == "expand":
        if a.add_voice is not None:
            expanded, ids = with_new_voice(score, a.add_voice)
            return expanded, dict(cells=[(v,b) for b in range(1,len(score.rows)+1) for v in ids])
        after = a.after or len(score.rows)
        if after > len(score.rows):
            fail("--after is past the end of this score.")
        return score, dict(after=after, bars=a.bars)
    try:
        bounds = list(map(int, a.bars.split(":")))
    except ValueError:
        fail("--bars expects a bar number, -1 (all bars), or an inclusive range such as 4:5 or 6:-1.")
    if bounds == [-1]:
        bounds = [1, len(score.rows)]
    elif len(bounds) == 2 and bounds[1] == -1:
        bounds[1] = len(score.rows)
    if len(bounds) > 2 or not 1 <= bounds[0] <= bounds[-1] <= len(score.rows):
        fail("Invalid inclusive bar range.")
    fixed = getattr(score, "fixed_voices", set())
    voices = [v for v in score.voices if v not in fixed]
    if a.voice is not None:
        requested = {v.strip() for group in a.voice for v in group.split(",")}
        if "" in requested:
            fail("Empty voice ID; use e.g. --voice 1,2,3.")
        unknown = requested.difference(score.voices)
        if unknown:
            fail(f"Unknown voice ID(s): {', '.join(sorted(unknown))}. Available: {', '.join(score.voices)}.")
        if requested.intersection(fixed):
            fail("Unpitched percussion is context-only; choose pitched voices for infill.")
        voices = [v for v in voices if v in requested]
    if not voices:
        fail("No pitched voices available for infill.")
    return score, dict(cells=[(v, b) for b in range(bounds[0], bounds[-1] + 1) for v in voices])


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    try:
        if a.command == "train":
            a.size = a.size or ("tiny" if a.recipe == "tiny" else "S")
            train(a)
            return
        if a.output.exists():
            raise ValueError("Output already exists; choose a new file.")
        if a.command == "encode":
            score = read_score(a.input, percussion_context=True)
            net, tok = load_bundle(a.model, a.device)
            arr = encode(net, tok, score, a.layer, a.pool)
            with a.output.open("xb") as f:
                np.save(f, arr)
            return
        suffix = a.output.suffix.lower()
        if suffix not in EXTENSIONS | {".abc"}:
            raise ValueError("Generate output must end in .abc, .musicxml, .xml, or .mxl.")
        score, selection = resolve_canvas(a, p)
        net, tok = load_bundle(a.model, a.device)
        display = nullcontext()
        if a.demo:
            from .demo import TerminalDemo
            display = TerminalDemo()
        with display as trace:
            result = generate(net, tok, score, **selection, density=a.density or "auto", trace=trace,
                              planner_seed=getattr(a,"seed",None))
            status = write_generation(a.output, score, selection, result, strict=a.strict)
            if trace is not None:
                trace.replay()
        print(json.dumps(result.metrics))
        if status:
            raise SystemExit(status)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.exit(1, f"diffugue: {exc}\n")


if __name__ == "__main__":
    main()
