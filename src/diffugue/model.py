"""Shared bidirectional backbone and strict, portable model bundles."""

import hashlib
import json
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_model, save_model
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM

TOKENIZER = Path(__file__).parent / "resources" / "tokenizer.json"
SHA = "b8d7cbedd48016543701d330483eed0471b0ff7bfd3141f868c552496f489300"
HUB_REPO = "naivecynics/Diffugue"
RELEASE_SIZES = ("S", "M", "L")
SIZES = {
    "tiny": (64, 2, 128, 4, 16),
    "S": (768, 12, 3072, 12, 64),
    "M": (1024, 16, 4096, 16, 64),
    "L": (1280, 20, 5120, 20, 64),
}


def tokenizer(path=TOKENIZER):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Tokenizer is not the V4 release tokenizer.")
    tok = Tokenizer.from_file(str(path))
    tok.model.dropout = None
    return tok


def new_config(size):
    h, layers, ff, heads, dim = SIZES[size]
    tok = tokenizer()
    return LlamaConfig(
        hidden_size=h,
        num_hidden_layers=layers,
        intermediate_size=ff,
        num_attention_heads=heads,
        head_dim=dim,
        tie_word_embeddings=True,
        max_position_embeddings=512 if size == "tiny" else 4096,
        vocab_size=tok.get_vocab_size(),
        use_cache=False,
        pad_token_id=tok.token_to_id("<pad>"),
    )


def device_for(name):
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    return torch.device(name)


def inference_dtype(device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float16 if device.type == "mps" else torch.float32


def forward(net, ids, valid=None, *, hidden=False, logits_to_keep=None):
    # Explicit additive mask: all real queries see every non-pad key, including future ones.
    valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid.bool()
    dtype = next(net.parameters()).dtype
    b, n = ids.shape
    bias = torch.zeros((b, 1, 1, n), device=ids.device, dtype=dtype)
    bias.masked_fill_(~valid[:, None, None, :], torch.finfo(dtype).min)
    return net(
        input_ids=ids,
        attention_mask=bias.expand(-1, -1, n, -1),
        position_ids=(valid.long().cumsum(1) - 1).clamp_min(0),
        use_cache=False,
        output_hidden_states=hidden,
        **({"logits_to_keep": logits_to_keep} if logits_to_keep is not None else {}),
    )


def save_bundle(net, directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    net.config.save_pretrained(root)
    save_model(net, str(root / "model.safetensors"))
    (root / "tokenizer.json").write_bytes(TOKENIZER.read_bytes())


def release_stem(index, size):
    data = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format_version") != 1:
        raise ValueError("Unsupported Diffugue release index.")
    models = data.get("models")
    stem = models.get(size) if isinstance(models, dict) else None
    if not isinstance(stem, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", stem):
        raise ValueError(f"Invalid checkpoint entry for {size} in params.json.")
    return stem


def bundle_files(source):
    path = Path(source)
    if path.is_dir():  # Conventional local training or resume bundle
        weights, cfg = path / "model.safetensors", path / "config.json"
    elif path.suffix == ".safetensors":
        weights, cfg = path, path.with_suffix(".json")
    elif path.name in RELEASE_SIZES:
        root = path.parent
        index = root / "params.json"
        local = [p for p in root.glob(f"v4_cpt_{path.name.lower()}_*.safetensors") if p.is_file()]
        if index.is_file() and (str(source) not in RELEASE_SIZES or local or
                                (root/"tokenizer.json").is_file()):
            stem = release_stem(index, path.name)
        elif local:
            if len(local) != 1:
                raise ValueError("Ambiguous local release; pass the .safetensors path.")
            stem = local[0].stem  # Local checkouts predating the index.
        elif str(source) in RELEASE_SIZES:
            index = Path(hf_hub_download(HUB_REPO, "params.json"))
            stem = release_stem(index, path.name)
            # Standard Hub cache path: snapshots/<commit>/params.json.
            revision = index.parent.name
            return tuple(Path(hf_hub_download(HUB_REPO, name, revision=revision))
                         for name in (stem+".safetensors", stem+".json", "tokenizer.json"))
        else:
            raise FileNotFoundError(f"No local release for {path}")
        weights, cfg = root / (stem + ".safetensors"), root / (stem + ".json")
    else:
        raise FileNotFoundError(f"No Diffugue checkpoint at {path}")
    return weights, cfg, weights.parent / "tokenizer.json"


def load_bundle(source, device="auto"):
    weights, cfg, tok_file = bundle_files(source)
    for required in (weights, cfg, tok_file):
        if not required.is_file():
            raise FileNotFoundError(required)
    tok = tokenizer(tok_file)
    config = LlamaConfig.from_json_file(str(cfg))
    if (
        config.vocab_size != tok.get_vocab_size()
        or config.pad_token_id != tok.token_to_id("<pad>")
    ):
        raise ValueError("Model vocabulary is incompatible with tokenizer.")
    net = LlamaForCausalLM(config)
    load_model(net, str(weights), strict=True, device="cpu")
    dev = device_for(device)
    return net.to(device=dev, dtype=inference_dtype(dev)).eval(), tok
