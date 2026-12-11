"""Voice–measure mask budgets and whole-bar context windows."""

import re
from functools import lru_cache
from itertools import groupby


def split_bar(text):
    m = re.fullmatch(r"(.*?)(:?\|[\]|:]*(?:\d+(?:[-,]\d+)*)?|::)", text.strip())
    if not m:
        raise ValueError("Unsupported barline.")
    return m.groups()


def selection(score, opts):
    regions = opts["regions"]
    voices = list(score["voices"])
    if not regions:
        raise ValueError("Select at least one cell.")
    targets = set()
    for region in regions:
        start, length = region["start"], region["length"]
        if not region["voices"] or not set(region["voices"]) <= set(voices):
            raise ValueError("Unknown or empty voice selection.")
        if not (length >= 1 and 1 <= start <= start + length - 1 <= len(score["rows"])):
            raise ValueError("Measure selection out of range.")
        targets.update(
            (i, v)
            for i in range(start - 1, start - 1 + length)
            for v in region["voices"]
        )
    lo, hi = min(i for i, _ in targets), max(i for i, _ in targets) + 1
    return opts.get("mode", "fill"), targets, lo, hi - lo


DENSITIES = ("oracle", "sparse", "auto", "dense")


def plan_budgets(s, mode, targets, first, enc, density):
    """Absolute cell -> mask count, fixed before cropping (including suffix targets)."""
    if density not in DENSITIES:
        raise ValueError("Unknown density.")
    rows = s["rows"]
    order = list(s["voices"])
    if density == "oracle":
        budgets = {}
        for i, v in sorted(targets):
            body = rows[i][v]
            if mode == "fill" and s.get("full"):
                body = LEADING.sub("", body, count=1)
            n = len(enc(body))
            if not n:
                raise ValueError(
                    f"Oracle length needs a reference body at bar {i + 1}, voice {v}."
                )
            budgets[i, v] = n
        return budgets
    stop = first if mode == "continue" else len(rows)
    m = re.search(r"^M:(.+)$", s["header"], re.M)[1]
    meters = []
    for row in rows[:stop]:
        for raw in row.values():
            # Meter is structural; do not examine hidden notes, ornaments, or their length.
            fields = re.findall(r"\[M:([^\]]+)\]", LEADING.match(raw)[0])
            if fields:
                m = fields[-1]
                break
        meters.append(m)
    meters.extend([m] * (len(rows) - stop))

    @lru_cache(None)
    def donor(i, v):
        assert i < stop and (i, v) not in targets
        body = LEADING.sub("", rows[i][v], count=1)
        notes = re.sub(r'![^!]*!|"[^"]*"|\[[A-Za-z]:[^\]]*\]', "", body)
        return max(1, len(enc(body))), bool(re.search("[A-Ga-g]", notes))

    rank = {"sparse": 0.15, "auto": 0.5, "dense": 0.85}[density]
    budgets = {}
    for v in order:
        indices = sorted(i for i, w in targets if v == w)
        for _, run in groupby(
            enumerate(indices), lambda pair: (pair[1] - pair[0], meters[pair[1]])
        ):
            bars = [i for _, i in run]
            for j in range(0, len(bars), 4):
                dst = bars[j : j + 4]
                a, b = dst[0], dst[-1]
                k = len(dst)
                samepart = lambda w: (
                    s["voices"][w].split(" · ")[0] == s["voices"][v].split(" · ")[0]
                )
                pools = [
                    ([v], max(0, a - 8), min(stop, b + 9)),
                    ([v], 0, stop),
                    ([w for w in order if w != v and samepart(w)], 0, stop),
                    ([w for w in order if w != v], 0, stop),
                ]
                chosen = None
                for sources, lo, hi in pools:
                    eligible = [
                        (i, w)
                        for w in sources
                        for i in range(lo, hi)
                        if (i, w) not in targets and meters[i] == meters[a]
                    ]
                    if not eligible:
                        continue
                    lookup = set(eligible)
                    for n in range(k, 0, -1):
                        starts = [
                            (i, w)
                            for i, w in eligible
                            if all((i + d, w) in lookup for d in range(1, n))
                        ]
                        if starts:
                            break
                    starts.sort(key=lambda x: min(abs(x[0] - a), abs(x[0] - b)))
                    phrases = [
                        [donor(i + d, w) for d in range(n)] for i, w in starts[:24]
                    ]
                    sounding = [p for p in phrases if any(played for _, played in p)]
                    phrases = sorted(
                        sounding or phrases, key=lambda p: sum(n for n, _ in p)
                    )
                    chosen = [n for n, _ in phrases[round(rank * (len(phrases) - 1))]]
                    break
                chosen = chosen or [{"sparse": 5, "auto": 8, "dense": 12}[density]]
                for d, i in enumerate(dst):
                    budgets[i, v] = chosen[d % len(chosen)]
    return budgets


def _canvas(s, mode, lo, hi, targets, budgets, enc, mask):
    ids, groups, coords = [], [], []
    fixed = s["header"].rstrip() + "\n"
    initial = carry_state(s, lo) if lo else {}
    for i in range(lo, hi):
        fixed += f"[r:{hi - 1 - i}]"
        for v in s["voices"]:
            fixed += f"[V:{v}]"
            if i == lo:
                fixed += initial.get(v, "")
            body = s["rows"][i][v]
            if (i, v) not in targets:
                fixed += body
                continue
            if mode == "fill" and s.get("full"):
                fixed += LEADING.match(body)[0]
            ids.extend(enc(fixed))
            fixed = ""  # The barline belongs to the masked cell.
            n = budgets[i, v]
            groups.append(list(range(len(ids), len(ids) + n)))
            coords.append((i, v))
            ids.extend([mask] * n)
        fixed += "\n"
    ids.extend(enc(fixed))
    return ids, groups, coords


FIELDS = re.compile(r"\[([KMLQ]):([^\]\n]+)\]")
LEADING = re.compile(r"(?:\s*\[[KMLQ]:[^\]\n]+\])*")


def carry_state(s, lo):
    """Re-establish inline state from *visible past* only, including per-voice clefs."""
    by_voice = {v: {} for v in s["voices"]}
    for row in s["rows"][:lo]:
        for v, body in row.items():
            for k, val in FIELDS.findall(body):
                key = (
                    "clef"
                    if k == "K"
                    and re.match(r"(treble|bass|alto|tenor|perc|clef=)", val)
                    else k
                )
                by_voice[v][key] = f"[{k}:{val}]"
    return {v: "".join(state.values()) for v, state in by_voice.items()}


def fit_canvas(s, opts, enc, mask, limit, density="auto"):
    mode, targets, first, length = selection(s, opts)
    end = first + length
    total = end if mode == "continue" else len(s["rows"])
    budgets = opts["cell_budgets"] if "cell_budgets" in opts else plan_budgets(s, mode, targets, first, enc, density)

    def build(extra):
        left = min(first, extra if mode == "continue" else (extra + 1) // 2)
        right = min(total - end, extra - left)
        left = min(first, extra - right)
        lo, hi = first - left, end + right
        ids, groups, coords = _canvas(s, mode, lo, hi, targets, budgets, enc, mask)
        return (
            ids,
            groups,
            coords,
            dict(
                first_bar=lo + 1,
                last_bar=hi,
                total_bars=len(s["rows"]),
                token_limit=limit,
            ),
        )

    extra = total - length
    whole = build(extra)
    if len(whole[0]) <= limit:
        return whole
    low, high = (1 if mode == "continue" else 0), extra - 1
    best = None
    while low <= high:
        mid = (low + high) // 2
        candidate = build(mid)
        if len(candidate[0]) <= limit:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if best is None:
        raise ValueError(
            f"Selection cannot fit within {limit} tokens. Select fewer bars or voices."
        )
    return best
