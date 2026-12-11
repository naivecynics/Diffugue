"""Greedy, one commitment per active voice–measure and forward pass."""

import re
import secrets
from dataclasses import dataclass
from functools import lru_cache

import torch

from .canvas import fit_canvas
from .lengths import new_part_budgets
from .model import forward
from .score import BAR, assemble_cells, duration


@dataclass
class Result:
    abc: str
    metrics: dict
    bodies: dict
    raw_cells: dict


@lru_cache(maxsize=4)
def _banned_ids(tok):
    special = set(tok.get_added_tokens_decoder())
    return sorted(
        special
        | {
            i
            for i in range(tok.get_vocab_size())
            if re.search(
                r"[\r\n]|\[[A-Za-z]:", tok.decode([i], skip_special_tokens=False)
            )
        }
    )


@torch.inference_mode()
def decode(net, tok, data, opts, density="auto", *, trace=None):
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    mask = tok.token_to_id("<mask>")
    ids, groups, coords, window = fit_canvas(
        data, opts, enc, mask, net.config.max_position_embeddings, density
    )
    positions = [list(g) for g in groups]
    x = torch.tensor([ids], device=next(net.parameters()).device)
    banned = _banned_ids(tok)
    commits = []
    if trace is not None:
        trace.start(data, window, coords, positions)
    while any(groups):
        active = [g for g in groups if g]
        where = [p for g in active for p in g]
        indices = torch.tensor(where, device=x.device)
        logits = forward(net, x, logits_to_keep=indices).logits[0].float()
        logits[:, banned] = -torch.inf
        conf, tokens = logits.softmax(-1).max(-1)
        sizes = [len(g) for g in active]
        winners = torch.stack([block.argmax() for block in conf.split(sizes)]).tolist()
        step, rows, offset = [], [], 0
        for g, k, n in zip(active, winners, sizes):
            step.append(g.pop(k))
            rows.append(offset + k)
            offset += n
        x[0, step] = tokens[rows]
        commits.append(step)
        if trace is not None:
            trace.step(where, tok.decode_batch([[t] for t in tokens.tolist()],
                                               skip_special_tokens=False),
                       conf.tolist(), step)
    out = x[0].tolist()
    if mask in out:
        raise ValueError("Unresolved mask in score.")
    bodies = {
        (i, v): tok.decode([out[p] for p in group], skip_special_tokens=False)
        for (i, v), group in zip(coords, positions)
    }
    meta = dict(
        nfe=len(commits),
        window=window,
        budgets=[
            dict(bar=i + 1, voice=v, tokens=len(group))
            for (i, v), group in zip(coords, positions)
        ],
        density="fixed" if "cell_budgets" in opts and "planner_seed" not in opts else density,
        budget_unit="cell_tokens_including_barline",
        input_tokens=len(ids),
        remaining_masks=0,
    )
    return bodies, meta, commits


def generate(net, tok, score, *, cells=None, after=None, bars=None, density="auto", trace=None, cell_budgets=None, planner_seed=None):
    """Cells are (voice ID, one-based physical bar). Continuation keeps only the prefix."""
    data = score.data()
    if cells is not None and after is None and bars is None:
        regions = [dict(start=b, length=1, voices=[v]) for v, b in sorted(set(cells))]
        opts = dict(mode="fill", regions=regions)
    elif cells is None and after is not None and bars is not None:
        if (
            not 1 <= after <= len(score.rows)
            or not 1 <= bars <= net.config.max_position_embeddings
        ):
            raise ValueError("Invalid continuation prefix or length.")
        if density == "oracle":
            raise ValueError("No oracle budget exists for new measures.")
        # Previous final barlines must not terminate a continued score.
        prefix = [r.copy() for r in score.rows[:after]]
        prefix[-1] = {
            v: (s[:-2] + "|" if s.endswith("|]") else s) for v, s in prefix[-1].items()
        }
        data["rows"] = prefix + [{v: "|" for v in score.voices} for _ in range(bars)]
        opts = dict(
            mode="continue",
            regions=[dict(start=after + 1, length=bars, voices=list(score.voices))],
        )
    else:
        raise ValueError("Specify cells or after and bars.")
    if cell_budgets is not None:
        targets = {(v, r["start"]) for r in opts["regions"] for v in r["voices"]}
        if (opts["mode"] != "fill" or density != "auto" or set(cell_budgets) != targets
                or any(type(n) is not int or not 1 <= n <= net.config.max_position_embeddings
                       for n in cell_budgets.values())):
            raise ValueError("Fixed budgets must match the infill cells and contain valid token counts.")
        opts["cell_budgets"] = {(b - 1, v): n for (v, b), n in cell_budgets.items()}
    elif cells and all(v in getattr(score,"new_voices",()) for v,b in cells):
        if density not in ("sparse","auto","dense"):
            raise ValueError("New voices have no oracle length.")
        seed = secrets.randbits(32) if planner_seed is None else planner_seed
        enc = lambda text: tok.encode(text,add_special_tokens=False).ids
        planned = new_part_budgets(score,cells,enc,density,seed)
        opts["cell_budgets"] = {(b-1,v):n for (b,v),n in planned.items()}
        opts["planner_seed"] = seed
    if planner_seed is not None and "planner_seed" not in opts:
        raise ValueError("Planner seed requires a new voice without fixed budgets.")
    raw, meta, _ = decode(net, tok, data, opts, density, trace=trace)
    if "planner_seed" in opts:
        meta.update(length_planner="phrase-v1", planner_seed=opts["planner_seed"])
    issues, bodies = [], {}
    for (i, v), cell in raw.items():
        barline = BAR.search(cell)
        body = bodies[i, v] = cell[:barline.start()] if barline else cell
        reasons = []
        if not barline:
            reasons.append("Missing generated barline.")
        elif cell[barline.end():].strip():
            reasons.append("Unexpected content after generated barline.")
        try:
            beats = duration(body)
            expected = score.target_units(i, after=after)
            if beats != expected:
                reasons.append(f"Duration {beats}; expected {expected} L units.")
        except ValueError as exc:
            reasons.append(str(exc))
        if reasons:
            issues.append(dict(bar=i+1, voice=v, message=" ".join(reasons)))
    meta.update(valid=not issues, issues=issues)
    selection = dict(cells=cells) if cells is not None else dict(after=after, bars=bars)
    return Result(assemble_cells(score, selection, raw), meta, bodies, raw)


@torch.inference_mode()
def encode(net, tok, score, layer=-1, pool="mean"):
    ids = tok.encode(score.interleaved(), add_special_tokens=False).ids
    if len(ids) > net.config.max_position_embeddings:
        raise ValueError("Score exceeds encoder context; select a shorter excerpt.")
    x = torch.tensor([ids], device=next(net.parameters()).device)
    # Do not materialize sequence × vocabulary logits for an encoding request.
    states = forward(net.model, x, hidden=True).hidden_states
    if not -len(states) <= layer < len(states):
        raise ValueError(f"Layer {layer} out of range for {len(states)} hidden states.")
    h = states[layer][0].float()
    if pool not in ("mean", "tokens"):
        raise ValueError("Choose mean or tokens.")
    return (h.mean(0) if pool == "mean" else h).cpu().numpy()
