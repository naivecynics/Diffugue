"""Masked-diffusion training. Torchrun sets RANK / WORLD_SIZE / LOCAL_RANK."""

import contextlib
import hashlib
import json
import math
import os
import random
import re
import tempfile
from bisect import bisect_right
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import LlamaForCausalLM

from .model import (
    SHA,
    device_for,
    forward,
    load_bundle,
    new_config,
    save_bundle,
    tokenizer,
)
from .musicxml import EXTENSIONS, read_score


def objective_sum(logits, targets, masked, prob):
    ce = torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), reduction="none"
    )
    return ((ce.view_as(targets) * masked) / prob).sum()


def loss_sum(net, ids, valid, mask_id):
    p = 0.001 + 0.999 * torch.rand((ids.shape[0], 1), device=ids.device)
    chosen = (torch.rand(ids.shape, device=ids.device) < p) & valid
    noisy = torch.where(chosen, mask_id, ids)
    return objective_sum(forward(net, noisy, valid).logits, ids, chosen, p)


def global_token_count(local_count, dev, world):
    count = torch.tensor(local_count, device=dev, dtype=torch.long)
    if world > 1:
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return count.item()


def corpus(folder, cache, tok, exclude):
    """Content-addressed per-document cache, shared safely by local DDP ranks."""
    folder = Path(folder)
    entries = []
    cache.mkdir(parents=True, exist_ok=True)
    suffixes = EXTENSIONS | {".abc"}
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in suffixes and p.is_file()):
        if path.relative_to(folder).as_posix() in exclude:
            continue
        raw = path.read_bytes()
        suffix = path.suffix.lower()
        prefix = b"v1" if suffix == ".abc" else b"xml-v2-xml2abc143:" + suffix.encode()
        key = hashlib.sha256(prefix + SHA.encode() + raw).hexdigest()
        dest = cache / (key + ".json")
        if not dest.is_file():
            try:
                text = read_score(path, percussion_context=True).interleaved()
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
            with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as tmp:
                json.dump([text, tok.encode(text, add_special_tokens=False).ids], tmp)
            os.replace(tmp.name, dest)
        entries.append(dest)
    if not entries:
        raise ValueError(f"No eligible ABC or MusicXML scores in {folder}.")
    return entries


def augmented_line(line, deterministic, augmented):
    # Only music inside cells is re-segmented. Never drop merges in a header,
    # measure tag, voice marker, or newline.
    if not line.startswith("[r:"):
        return deterministic.encode(line, add_special_tokens=False).ids
    chunks = re.split(r"(\[V:[\w-]+\])", line.rstrip("\n"))
    ids = deterministic.encode(chunks[0], add_special_tokens=False).ids
    for marker, body in zip(chunks[1::2], chunks[2::2]):
        ids.extend(deterministic.encode(marker, add_special_tokens=False).ids)
        ids.extend(augmented.encode(body, add_special_tokens=False).ids)
    if line.endswith("\n"):
        ids.extend(deterministic.encode("\n", add_special_tokens=False).ids)
    return ids


def document_window(text, ids, det, aug, augment, rng, limit):
    if not augment and len(ids) <= limit:
        return ids
    lines = text.splitlines(keepends=True)
    seq = [
        (
            augmented_line(s, det, aug)
            if augment
            else det.encode(s, add_special_tokens=False).ids
        )
        for s in lines
    ]
    cut = next(i for i, s in enumerate(lines) if s.startswith("[r:"))
    head = [token for row in seq[:cut] for token in row]
    offsets = [0]
    for row in seq[cut:]:
        offsets.append(offsets[-1] + len(row))
    body = [token for row in seq[cut:] for token in row]
    if head and len(head) + len(body) <= limit:
        return head + body
    room = limit - len(head)
    if room <= 0:
        raise ValueError("Header exceeds training context.")
    windows = [
        (offsets[bisect_right(offsets, start + room) - 1] - start, start)
        for start in offsets[:-1]
    ]
    used = max(n for n, _ in windows)
    if not used:
        raise ValueError("No complete training measure fits the context.")
    start = rng.choice([s for n, s in windows if n == used])
    return head + body[start : start + used]


def batch(files, indices, det, aug, chance, rng, limit, pad, dev):
    samples = []
    for ix in indices:
        text, ids = json.loads(files[ix].read_text())
        ids = document_window(
            text, ids, det, aug, chance and rng.random() < chance, rng, limit
        )
        samples.append(torch.tensor(ids))
    x = torch.nn.utils.rnn.pad_sequence(
        samples, batch_first=True, padding_value=pad
    ).to(dev)
    return x, x != pad


def train(a):
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    dev = device_for(a.device)
    if dev.type == "cuda":
        dev = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
        torch.cuda.set_device(dev)
    if world > 1:
        if dev.type == "mps":
            raise ValueError("Use CPU or CUDA for torchrun.")
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo")
    try:
        _train(a, dev, world, rank)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train(a, dev, world, rank):
    if a.init_from and a.resume:
        raise ValueError("--init-from and --resume are mutually exclusive.")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    source = a.resume or a.init_from
    if a.recipe == "cpt" and not source:
        raise ValueError("CPT requires --init-from or --resume.")
    torch.manual_seed(a.seed)
    if source:
        net, tok = load_bundle(source, "cpu")
    else:
        tok = tokenizer()
        net = LlamaForCausalLM(new_config(a.size))
    cfg = json.loads(
        (Path(__file__).parent / "resources" / "recipes.json").read_text()
    )[a.recipe]
    preset = (
        cfg["microbatch"],
        cfg["accum"],
        cfg["epochs"],
        cfg["peak_lr"],
        cfg["warmup_steps"],
    )
    bs = a.batch_size or preset[0]
    accum = a.accum or preset[1]
    drop = cfg["bpe_dropout"]
    chance = cfg["augment_probability"]
    aug = tokenizer()
    aug.model.dropout = drop or None
    exclude = set(Path(a.exclude).read_text().splitlines()) if a.exclude else set()
    cache = out / "cache"
    files = corpus(a.data, cache, tok, exclude)
    val = corpus(a.validation, cache, tok, exclude) if a.validation else []
    if set(files) & set(val):
        raise ValueError("Training and validation contain identical documents.")
    global_bs = bs * world * accum
    total = a.steps or math.ceil(len(files) / global_bs) * preset[2]
    stop = a.stop_after or total
    if min(bs, accum, total, stop) < 1 or a.save_every < 1:
        raise ValueError("Training counts must be positive.")
    net.to(
        dev,
        dtype=torch.bfloat16
        if dev.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32,
    )
    net.train()
    model = (
        DistributedDataParallel(
            net, device_ids=[dev.index] if dev.type == "cuda" else None
        )
        if world > 1
        else net
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=preset[3], weight_decay=0.1)
    warmup = preset[4]

    def schedule(step):
        s = step + 1
        if s <= warmup:
            return s / warmup
        if a.recipe != "cpt":
            return 1.0
        return 0.1 + 0.45 * (
            1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    sig = dict(
        recipe=a.recipe,
        total=total,
        seed=a.seed,
        world=world,
        batch=bs,
        accum=accum,
        corpus=hashlib.sha256("".join(p.name for p in files).encode()).hexdigest(),
    )
    start = 0
    if a.resume:
        state = torch.load(
            Path(a.resume) / "trainer.pt", map_location="cpu", weights_only=True
        )
        if state["signature"] != sig:
            raise ValueError(
                "Resume requires matching recipe, data, schedule and world size."
            )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
    pad = tok.token_to_id("<pad>")
    mask_id = tok.token_to_id("<mask>")
    last_epoch, perm = -1, []
    if rank == 0:
        print(
            f"global batch = {bs} x {world} x {accum} = {global_bs}; optimizer updates: {total}",
            flush=True,
        )
    for step in range(start, min(total, stop)):
        torch.manual_seed(a.seed + step * world + rank)
        rng = random.Random(a.seed + step * world + rank)
        optimizer.zero_grad(set_to_none=True)
        microbatches = []
        for micro in range(accum):
            ix = []
            for j in range(bs):
                pos = step * global_bs + (micro * world + rank) * bs + j
                epoch, offset = divmod(pos, len(files))
                if epoch != last_epoch:
                    perm = list(range(len(files)))
                    random.Random(a.seed + epoch).shuffle(perm)
                    last_epoch = epoch
                ix.append(perm[offset])
            ids, valid = batch(
                files,
                ix,
                tok,
                aug,
                chance,
                rng,
                net.config.max_position_embeddings,
                pad,
                "cpu",
            )
            microbatches.append((ids, valid))
        tokens = global_token_count(sum(v.sum().item() for _, v in microbatches), dev, world)
        # DDP averages gradients across ranks; undo that average. No /accum:
        # tokens already counts every non-pad token across the entire update.
        factor = world / tokens
        numerator = torch.zeros((), device=dev)
        for micro, (ids, valid) in enumerate(microbatches):
            ids, valid = ids.to(dev), valid.to(dev)
            sync = (
                model.no_sync()
                if world > 1 and micro + 1 < accum
                else contextlib.nullcontext()
            )
            with sync:
                subtotal = loss_sum(model, ids, valid, mask_id)
                numerator += subtotal.detach()
                (subtotal * factor).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        n = step + 1
        if n % a.save_every == 0 or n == min(stop, total):
            if world > 1:
                dist.all_reduce(numerator, op=dist.ReduceOp.SUM)
            dest = out / f"step-{n:06d}"
            if rank == 0:
                if dest.exists():
                    raise FileExistsError(dest)
                val_loss = None
                if val:
                    net.eval()
                    with torch.inference_mode():
                        val_sum, val_tokens = 0., 0
                        for i in range(len(val)):
                            ids, valid = batch(val, [i], tok, aug, 0.0, random.Random(i),
                                               net.config.max_position_embeddings, pad, dev)
                            val_sum += loss_sum(net, ids, valid, mask_id).item()
                            val_tokens += valid.sum().item()
                    val_loss = val_sum / val_tokens
                    net.train()
                tmp = Path(tempfile.mkdtemp(dir=out, prefix="checkpoint-"))
                save_bundle(net, tmp)
                torch.save(
                    dict(
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        step=n,
                        signature=sig,
                    ),
                    tmp / "trainer.pt",
                )
                tmp.rename(dest)
                print(
                    json.dumps(
                        dict(
                            step=n,
                            loss=numerator.item() / tokens,
                            valid_tokens=tokens,
                            validation=val_loss,
                            path=str(dest),
                        )
                    ),
                    flush=True,
                )
            if world > 1:
                dist.barrier()
