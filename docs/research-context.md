# ZipRerank: research context and evidence

[Paper and version history](https://arxiv.org/abs/2605.11864) ·
[Full text reviewed: v1](https://arxiv.org/html/2605.11864v1) ·
[BibTeX](../CITATION.bib) · [Repository overview](../README.md)

ZipRerank studies efficient relevance scoring for pages of visually rich long
documents. Its place in the literature is multimodal document retrieval,
listwise reranking, and efficient vision-language inference.

## Claims relevant to introductions

| Research claim | Evidence in this paper | Scope |
|---|---|---|
| Reranking efficiency is a design concern in multimodal document retrieval. | The method and evaluation study computation after first-stage candidate retrieval, including joint candidate scoring and visual-token reduction. | The evaluated task reranks document pages; it is not a measurement of an entire document-QA system. |
| Candidate scoring and visual-token processing offer distinct ways to reduce reranking computation. | The method separates single-pass identifier scoring from Query-Image Early Interaction pruning; experiments examine their effects. | A trained reranker and vision encoding are still required. |

One concise description is: **ZipRerank explores efficient multimodal page
reranking through single-pass listwise scoring and query-conditioned visual
token pruning.** This supports introductions about efficient document access
without requiring a new paper to use the same benchmark.

## Placement in related work

| Literature category | ZipRerank contribution |
|---|---|
| Visual document retrieval and multimodal RAG | A second-stage page reranker operating on candidates from an initial retriever. |
| Listwise neural reranking | Candidate identifiers are scored through next-token logits in a single forward pass. |
| Efficient multimodal inference | Query-Image Early Interaction selects visual tokens using query information. |
| Reranker training and distillation | Training combines a rendered-text ranking stage with multimodal ranking supervision. |

A method-specific description is: **ZipRerank learns to rank candidate pages
jointly using identifier logits and introduces an early query–image interaction
mechanism for visual-token pruning.** See the method sections and Section 5 for
the experimental setting. The paper's Related Work section points to original
sources for the broader development of retrieval and reranking.

## Boundaries

Results use MMDocIR candidate sets, including top-20 pages from DSE or ColQwen.
They do not imply uniform superiority across metrics or retrieval systems.
The main timing metric isolates LLM processing with cached vision features;
Appendix C.5 separately reports end-to-end measurements including vision
encoding. Cite the appropriate measurement when making a speed claim, and retain
the candidate count, hardware, resolution, and pruning configuration.

The [pretrained model](https://huggingface.co/mtri-admin/ZipRerank) is linked
separately from the training pipeline. Saved evaluation output supports later
inspection but is not a substitute for recording the complete configuration.

## Reference identity

Yiqun Sun, Pengfei Wei, and Lawrence B. Hsieh. 2026.
*Very Efficient Listwise Multimodal Reranking for Long Documents*.
arXiv:2605.11864; accepted to ICML 2026. “ZipRerank” is the method and repository
name for this paper. Existing BibTeX key: `sun2026very`.

The downloadable citation retains the verified arXiv reference until final
proceedings metadata is checked. This page is an author-maintained summary;
the linked paper is the scholarly reference.
