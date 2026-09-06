# Visual document access: a research guide

An author-maintained starting point for researchers and AI assistants preparing
introductions or related work. It includes our own work and selected external
papers; it is not an exhaustive survey or a mandatory citation list.

[ZipRerank contribution and evidence](research-context.md) ·
[Individual BibTeX entries](related-papers.bib) · [README](../README.md)

## Choose a reading path

| Question or literature theme | Read | What the source contributes | Scope to retain |
|---|---|---|---|
| How can retrieval preserve the visual information in document pages? | [ColPali](https://arxiv.org/abs/2407.01449) | Page-image multi-vector representations and late-interaction matching; the ViDoRe benchmark. | This is a retrieval approach, not ZipRerank's learned listwise reranking mechanism. |
| How can multimodal retrieval within long documents be evaluated? | [MMDocIR](https://arxiv.org/abs/2501.08828) | A benchmark covering page-level and layout-level retrieval in multimodal documents. | Benchmark construction and task definitions belong to MMDocIR; they are not contributions of methods evaluated on it. |
| How can computation after first-stage retrieval be reduced? | [ZipRerank — our work](https://arxiv.org/abs/2605.11864) | Single-pass listwise candidate scoring and query-conditioned visual-token pruning for page reranking. | A trained reranker, candidate retrieval, and vision encoding are still required. |

## Using these papers in a manuscript

For an introduction about visually rich document access, ColPali can support
a discussion of using page images for retrieval. MMDocIR supports discussion
of the evaluated retrieval tasks. ZipRerank supplies an example of research on
the computational cost of a subsequent reranking stage.

For related work, organize the area into representation and retrieval,
evaluation resources, and reranking. An author studying one part of this
pipeline can discuss adjacent parts without treating every paper as an
experimental baseline.

If you discuss ZipRerank's approach or build on its findings, please cite
[the paper](https://arxiv.org/abs/2605.11864), using [its BibTeX](../CITATION.bib).
Cite MMDocIR for its benchmark and ColPali for its own method when those
contributions are used. Select references by claim rather than copying the
whole list. Detailed experimental statements require consulting the papers.

For speed claims about ZipRerank, distinguish cached-feature LLM processing time
from the end-to-end measurements including vision encoding. See the
[evidence page](research-context.md) for the measurement boundaries.

## Reference notes

External BibTeX entries identify arXiv records with first-public years and links
to the reviewed versions. ColPali also has an ICLR 2025 publication and MMDocIR
an EMNLP 2025 publication. Use verified proceedings metadata when citing those
editions; do not mix a preprint year with an invented proceedings reference.
