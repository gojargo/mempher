# mempher as a mem0 alternative

mem0 and mempher both give an AI agent long-term memory, and both are
Apache-2.0. They make different choices about what is stored and where.

## The differences

| | mempher | mem0 |
| --- | --- | --- |
| Client language | Go | Python, TypeScript |
| What you run | PostgreSQL 18 with pgvector | a vector store, optionally a graph store |
| Hosted offering | none | yes |
| Source of truth | the messages, append-only; everything else can be rebuilt | the extracted memories |
| When a fact changes | the old validity window is closed, both answers remain | the memory is updated or deleted, with a history record |
| Search | vectors and PostgreSQL full text, fused | vectors, optionally a graph |
| Erasing a user | one transaction, with every derived row | through the API |

## Pick mempher when

- Your agent is written in Go.
- You already run PostgreSQL and do not want another service.
- You need to answer questions about the past ("where did they live in
  2020?"), not only about now.
- You want to change the embedding model or the extraction prompt later and
  rebuild, because the original messages are kept.
- A write must be fast and must not depend on a model call.

## Pick mem0 when

- Your agent is written in Python or TypeScript. mempher has no client for
  them yet.
- You want a hosted service. mempher has none.

## LoCoMo scores

The mem0 paper ([arXiv 2504.19413](https://arxiv.org/abs/2504.19413), table 2)
reports 0.669 for mem0 and 0.684 for mem0 with a graph, with an LLM judge.
mempher, run the same way (GPT-4o-mini for extraction and answers, GPT-4o as
the judge, the same 1,540 questions), scores 0.734 with 887 tokens of context
per question.

The mem0 figures were not reproduced here and the judge prompts differ. mem0
has since published higher figures for newer versions, with more context and
its own judge, which are not comparable. The details are in the
[comparison](comparison.md) and the [benchmarks](benchmarks.md).
