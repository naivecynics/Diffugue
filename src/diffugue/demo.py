"""Replay cached raw decoder frames after export; never wait on input during inference."""

import os
import json
import re
import shutil
import sys
import time
import tempfile
import unicodedata
from bisect import bisect_right
from .score import METER_PREFIX


# Predictions brighten from muted blue to pale blue as confidence rises.
CUTS = (.10, .30, .60, .85, .97)
INKS = ("54749c", "6086b2", "7199c6", "86afda", "9ac3eb", "afd6ff")
INDEXED = (60, 67, 68, 110, 153, 159)

def palette():
    rgb = (os.environ.get("COLORTERM", "").lower() in {"truecolor", "24bit"}
           or os.environ.get("TERM", "").endswith(("-direct", "-truecolor"))
           or os.environ.get("TERM_PROGRAM") in {"iTerm.app", "WezTerm", "vscode", "ghostty"})
    return tuple("38;2;" + ";".join(map(str, bytes.fromhex(stop))) for stop in INKS) if rgb else tuple(
        f"38;5;{index}" for index in INDEXED)


def clean(text):
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def score_line(header):
    fields = dict(re.findall(r"^([MKQ]):([^\r\n]*)", header, re.M))
    values = []
    for field, label in (("M", "Meter"), ("K", "Key")):
        value = fields.get(field, "").partition("%")[0].strip()
        if value:
            values.append(f"{label} {clean(value)}")
    # Quoted tempo words (even those containing digits) are not a metronome mark.
    tempo = re.sub(r'"[^"]*"', "", fields.get("Q", "")).partition("%")[0].strip()
    mark = re.fullmatch(r"(?:(.+?)\s*=\s*)?(\d+(?:\.\d+)?)", tempo)
    if mark:
        values.append(f"{mark[2]} BPM")
    return "  ·  ".join(values)


def read_key():
    """Read one manual control without echo, preserving Ctrl-C and shell settings."""
    if os.name == "nt":
        import msvcrt
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
            return None
        return key.lower()
    import termios
    import tty
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        return os.read(fd, 1).decode("ascii", errors="replace").lower()
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, saved)


def columns(text):
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def fit(text, limit):
    if columns(text) <= limit:
        return text
    used = 0
    for i, c in enumerate(text):
        used += columns(c)
        if used > limit:
            return text[:i]
    return text


def layout(wants, available):
    """Keep short parts compact. Split into bands only if readable minima won't fit."""
    pages, page, used = [], {}, 0
    for v, desired in wants.items():
        minimum = min(8, desired, available)
        if page and used + 2 + minimum > available:
            pages.append(page)
            page, used = {}, 0
        used += minimum + (2 if page else 0)
        page[v] = minimum
    if page:
        pages.append(page)
    for page in pages:
        spare = available - sum(page.values()) - 2 * (len(page) - 1)
        for _ in range(spare):
            hungry = [v for v in page if page[v] < wants[v]]
            if not hungry:
                break
            v = min(hungry, key=page.get)
            page[v] += 1
    return pages


class TerminalDemo:
    def __enter__(self):
        self.out = sys.stderr
        self.tty = self.out.isatty() and os.environ.get("TERM") != "dumb"
        self.manual = self.tty and sys.stdin.isatty()
        self.color = self.tty and "NO_COLOR" not in os.environ
        self.palette = palette()
        if not self.manual:
            return None
        self.frames = tempfile.SpooledTemporaryFile(max_size=2**20, mode="w+t", encoding="utf-8")
        print("DIFFUGUE · Decoding…", file=self.out, flush=True)
        return self

    def __exit__(self, *_):
        if hasattr(self, "frames"):
            self.frames.close()

    def start(self, data, window, coords, positions):
        self.data, self.window = data, window
        self.cells = dict(zip(coords, positions))
        self.subtitle = score_line(data.get("header", ""))
        self.steps = max(map(len, positions))
        self.fixed, self.tokens, self.fresh = set(), {}, set()
        self.wants = {v: max(1, columns(clean(name))) for v, name in data["voices"].items()}
        self.focus = coords[0][1]
        self.bar_focus = min(i for i, _ in self.cells) - 1
        self.n = 0

    def step(self, where, text, probs, committed):
        self.frames.write(json.dumps([where, text, probs, committed], separators=(",", ":")) + "\n")

    def replay(self):
        print("Decode complete · Enter: replay raw frames   q: skip", file=self.out, flush=True)
        while True:
            key = read_key()
            if key in ("", "\x04", "q"):
                return
            if key in ("\r", "\n"):
                break
        self.frames.seek(0)
        self.skip = False
        self.out.write("\033[?1049h")
        try:
            self.draw()
            for frame in self.frames:
                if self.skip:
                    return
                self.show_step(*json.loads(frame))
        finally:
            self.out.write("\033[?1049l")
            self.out.flush()

    def show_step(self, where, text, probs, committed):
        self.tokens.update((p, (clean(t), prob)) for p, t, prob in zip(where, text, probs))
        self.fresh = set(committed)
        self.n += 1
        self.draw()
        self.fixed.update(self.fresh)
        self.fresh.clear()
        if self.n == self.steps and not self.skip:
            self.draw()  # Show the final score with no pending commitments.

    def paint(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color and code else text

    def ink(self, state, probability):
        if state == "fixed":
            return "97"
        blue = self.palette[bisect_right(CUTS, probability)]
        return blue + ";4" if state == "commit" else blue

    def draw(self):
        if not self.tty:
            if self.n == 0 and self.subtitle:
                print(self.subtitle, file=self.out, flush=True)
            return
        while True:
            pages, index = self.draw_page()
            if not self.manual:
                time.sleep(0.18)
                return
            key = read_key()
            if key in ("[", "]") and len(pages) > 1:
                page = pages[(index + (1 if key == "]" else -1)) % len(pages)]
                self.focus = next(iter(page))
                continue
            if key in ("j", "k"):
                self.bar_focus = max(self.window["first_bar"] - 1, min(
                    self.last_start, self.first_shown + (1 if key == "j" else -1)))
                continue
            if key in ("", "\x04", "q"):
                self.skip = True
                return
            if key == "a":
                self.manual = False
                return
            if key in ("\r", "\n"):
                return

    def draw_page(self):
        cols, lines = shutil.get_terminal_size()
        lo, hi = self.window["first_bar"] - 1, self.window["last_bar"]
        height = max(1, lines - 7)
        self.last_start = max(lo, hi - height)
        first = self.first_shown = max(lo, min(self.bar_focus, self.last_start))
        last = min(hi, first + height)
        prepared = {}
        for i in range(first, last):
            for v in self.wants:
                cell = self.cells.get((i, v))
                if cell is None:
                    pieces = [(clean(self.data["rows"][i][v]), "")]
                else:
                    positions = cell
                    prefix = METER_PREFIX.match(self.data["rows"][i][v])
                    pieces = [(clean(prefix[0]), "")] if prefix else []
                    for p in positions:
                        if p not in self.tokens:
                            pieces.append(("@", "2"))
                            continue
                        t, prob = self.tokens[p]
                        state = "commit" if p in self.fresh else "fixed" if p in self.fixed else "guess"
                        code = self.ink(state, prob)
                        pieces.append((t, code))
                length = sum(columns(t) for t, _ in pieces)
                self.wants[v] = max(self.wants[v], length)
                prepared[i, v] = pieces, length
        pages = layout(self.wants, max(1, cols - 7))
        index = next(j for j, page in enumerate(pages) if self.focus in page)
        visible = pages[index]
        labels = []
        for v, width in visible.items():
            name = clean(self.data["voices"][v])
            label = name if columns(name) <= width else fit(name, width - 1) + "…"
            labels.append(label + " " * (width - columns(label)))
        header = "BAR   " + "  ".join(labels)
        status = ""
        if len(pages) > 1:
            status += f"   parts {index + 1}/{len(pages)}"
        if last - first < hi - lo:
            status += f"   bars {first+1}–{last}/{hi}"
        view = [self.paint("DIFFUGUE", "1") + " · raw replay" + status, fit(self.subtitle, cols - 1), header]
        for i in range(first, last):
            row = [f"{i + 1:>3}   "]
            for v, width in visible.items():
                pieces, length = prepared[i, v]
                room = width - int(length > width)
                for t, code in pieces:
                    if room <= 0:
                        break
                    part = fit(t, room)
                    row.append(self.paint(part, code))
                    room -= columns(part)
                    if part != t:
                        break
                row.append(("…" if length > width else "") + " " * room + "  ")
            view.append("".join(row).rstrip())
        if self.color:
            scale = "".join(self.paint(f" {pct}% ", self.ink("guess", pct / 100))
                            for pct in (0, 10, 30, 60, 85, 97))
            keyline = "top-1 p  " + scale + "  " + self.paint("next commit", self.ink("commit", .91)) + "   " + self.paint("committed", self.ink("fixed", .91))
            view.append(keyline)
        if self.manual:
            hint = "Enter: finish" if self.n == self.steps and not self.fresh else "Enter: next   a: auto"
            nav = ("   [/]: parts" if len(pages) > 1 else "") + ("   j/k: bars" if last-first < hi-lo else "")
            view.append(hint + nav + "   q: exit")
        self.out.write("\033[H\033[J" + "\n".join(view))
        self.out.flush()
        return pages, index
