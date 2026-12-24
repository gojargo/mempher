# mempher as a Zep and Graphiti alternative

Zep and mempher both extract facts from conversations and keep the time over
which each fact holds. Zep stores them in a graph; mempher stores them in
PostgreSQL tables.

## The differences

| | mempher | Zep (Graphiti) |
| --- | --- | --- |
| Client language | Go | Python, or SDKs for Zep Cloud |
| What you run | PostgreSQL 18 with pgvector | Graphiti and a graph database (Neo4j, FalkorDB and others), or Zep Cloud |
| Hosted offering | none | yes |
| Facts | triples with validity windows, in tables | graph edges that carry validity times |
| When a fact changes | the old window is closed, both answers remain | the old edge is invalidated, both remain |
| Search | vectors and PostgreSQL full text, fused | vectors, BM25 and graph traversal |
| Source of truth | the messages, append-only; everything else can be rebuilt | the episodes and the graph |
| License | Apache 2.0 | Apache 2.0 (Graphiti) |

## Pick mempher when

- You want temporal facts without running a graph database.
- Your agent is written in Go.
- You want one PostgreSQL database to back up, secure and erase from.

## Pick Zep when

- You want a hosted service, or a Python client. mempher has neither yet.
- Your questions need deep graph traversal. mempher follows the links between
  entities, but it is not a graph database.

## LoCoMo, graded with Zep's prompts

Zep publishes its LoCoMo harness
([getzep/zep, benchmarks/locomo](https://github.com/getzep/zep/tree/main/benchmarks/locomo)).
mempher was run with the same answer prompt and grader prompt, the same
models (`gpt-4o-mini` at temperature 0) and the same 1,540 questions.

| Context per question | Zep, mean of 10 runs | mempher, mean of 5 runs |
| --- | --- | --- |
| about 500 tokens | 0.737 (504 tokens) | 0.754 (497 tokens) |
| about 1,300 tokens | 0.801 (1,377 tokens) | 0.787 (1,278 tokens) |
| about 1,800 to 2,000 tokens | 0.803 (1,996 tokens) | 0.809 (1,796 tokens) |

Zep's runs use Zep Cloud with a cross-encoder reranker. mempher used
PostgreSQL alone. Zep's figures are a mean of ten runs whose spread is about
half a point. mempher's are a mean of five runs over one ingestion, whose
spread is under half a point, and a new ingestion moves them by up to a
point, so the two larger sizes are a tie.
Zep's site reports higher figures from other models and settings, which were
not reproduced. Everything that differs is listed in the
[comparison](comparison.md).
