## DIFFUGUE: Discrete Diffusion Language Modeling for Symbolic Music Representation and Generation

[📄 Paper](https://arxiv.org/abs/2612.06339) · [🎼 Demo](https://naivecynics.github.io/Diffugue/) · [<img src="docs/assets/octocat.png" width="18" height="18" alt=""> GitHub](https://github.com/naivecynics/Diffugue) · [🤗 Weights](https://huggingface.co/naivecynics/Diffugue)

Diffugue learns to represent and generate symbolic music by reconstructing masked passages across parts and measures. The same model can **fill gaps**, **continue a score**, **add a new part**, or **extract score representations**.

<p align="center">
  <img src="https://naivecynics.github.io/Diffugue/assets/spiral-mask.gif" alt="After the Downbeat: across eight bars, one of three voices is kept in turn while Diffugue fills the other two.">
</p>

### Two demos

**Expand · Corelli, Trio Sonata Op. 3 No. 1, Grave.** Diffugue adds a viola between the second violin and the continuo for all 19 bars, turning the trio into a quartet without changing the original parts.

```bash
uv run diffugue expand --input examples/corelli_trio.musicxml --add-voice Viola --seed 42 --model L --demo --output corelli-viola.musicxml
```

**Infill · Chameleon.** The rhythm section plays alone in bars 5–13. Diffugue fills in the tenor sax, trumpet and trombone parts together.

```bash
uv run diffugue infill --input examples/chameleon.musicxml --voice 1,2,3 --bars 5:13 --model L --demo --output chameleon-filled.musicxml
```

### Using your own scores

Pass an ABC, MusicXML or MXL file with `--input`. The inference pipeline is simple and flexible: adapt the [masking](src/diffugue/canvas.py) or [decoding](src/diffugue/generation.py) to your own workflow.

MusicXML and MXL imports use a bundled [xml2abc](src/diffugue/vendor/NOTICE.md) for ABC grouping and slurs. Cells outside the editable ABC subset retain their explicit XML-derived note lengths. XML output patches the original score rather than re-engraving untouched parts.

| Task | Selection |
| --- | --- |
| Continue the score | `expand --bars 4` appends four bars across all voices. Add `--after B` to write a new ending after bar B. |
| Add a part | `expand --add-voice Viola` writes a viola part across the score. |
| Rewrite selected parts | `infill --voice 1,2 --bars 5:13` selects both voices, from bar 5 through 13 inclusive. |
| Rewrite a whole part | `infill --voice 2 --bars -1` selects every bar in voice 2. |
| Encode a score | `uv run diffugue encode --input examples/corelli_trio.musicxml --output corelli.npy` saves one vector for the whole score. |

Decoding uses greedy bar-hop: at each step, the model commits one token in each unfinished voice–measure. `--density sparse|auto|dense` controls how many tokens each cell gets; for infill, `--density oracle` uses the original token counts. Long scores are cropped around the selection at whole-bar boundaries.

For score representations, `encode` returns the mean of the last-layer token representations by default. Use `--pool tokens` to keep one vector per token, or `--layer N` to choose a layer.

### Training

Training averages the masked loss (weighted by inverse mask probability) over all non-padding tokens in an optimizer update, across devices and gradient accumulation steps.

```bash
uv run diffugue train --recipe tiny --device cpu --data examples --steps 20 --output runs/tiny
uv run diffugue infill --input examples/corelli_trio.musicxml --model runs/tiny/step-000020 --voice 2 --bars 4 --output tiny-draft.abc
```

### License

Diffugue code: [MIT](LICENSE). Weights, model configurations, and the shared tokenizer: [CC BY-NC 4.0](https://huggingface.co/naivecynics/Diffugue/blob/main/LICENSE). The bundled [converters](src/diffugue/vendor/NOTICE.md) and [example scores](examples/README.md) retain their own terms.
