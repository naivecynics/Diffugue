# xml2abc

W.G. Vree and contributors, xml2abc version 143.
Upstream: https://wim.vree.org/svgParse/xml2abc.html

This is the same standalone Python script used in the Diffugue research
pipeline (the abctoolkit variant, which retains the stemless decoration).
SHA-256: `9814838e515d3e1ba1c5e0b8565e953a16f4633702ca14f4890a948bb150ab7f`.
The source and its copyright notice are reproduced unchanged. Its own
notice grants the GNU Lesser General Public License without a version
number; a copy of version 2.1 is included in COPYING.LESSER. This tool
is independent of the model weights and their license.

# abc2xml

Willem G. Vree and contributors, abc2xml version 238.
Upstream: https://wim.vree.org/svgParse/abc2xml.html

This is the unmodified abctoolkit copy from the research repository,
including its original LGPL notice (see COPYING.LESSER).
SHA-256: `e6ae3f186c8fa2e3924fe991da064a179c02a5d970a535adcb9aaeb1d6393f5b`.
It is provided as a standalone utility, not the CLI’s default exporter.
Run it from the repository root with its optional parser dependency:

```sh
uv run --with pyparsing==3.2.3 python src/diffugue/vendor/abc2xml.py -o out input.abc
```
