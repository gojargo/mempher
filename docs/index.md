# Long-term memory for AI agents, in one PostgreSQL database

mempher is an open-source Go library that gives an agent a memory that lasts
across conversations. You write what was said. Later you ask a question and
get back the relevant messages and the facts known about the user.

It runs in one PostgreSQL database with pgvector. There is no vector service,
no graph database and no sidecar.

```sh
go get github.com/gojargo/mempher
```

## Why it is different

- **One database.** The logic is SQL functions in a `mempher` schema, called
  by a thin Go package.
- **Writes call no model.** An append is one round trip, about 0.45 ms.
  Embedding and fact extraction happen in a background worker.
- **Facts keep their history.** When something changes, the old fact is closed
  at the date it stopped being true. "Where do they live?" and "where did they
  live in 2020?" both have an answer.
- **The messages are the source of truth.** Vectors, facts and entities are
  derived from an append-only log and can be rebuilt after a model or a prompt
  changes.
- **Erasing a user is one transaction**, with every derived row.

## How it scores

On LoCoMo, graded with the prompts and models of Zep's published harness:

| Context per question | Zep, mean of 10 runs | mempher, mean of 5 runs |
| --- | --- | --- |
| about 500 tokens | 0.737 | 0.754 |
| about 1,300 tokens | 0.801 | 0.787 |
| about 1,800 to 2,000 tokens | 0.803 | 0.809 |

The setups and what differs between them are in the
[comparison](comparison.md). Latency, LongMemEval retrieval and the other
LoCoMo runs are in the [benchmarks](benchmarks.md).

## Read on

| | |
| --- | --- |
| [Concepts](concepts.md) | the log and its projections, validity windows, forgetting |
| [Entities](entities.md) | aliases, merging, walking the graph |
| [Schema](schema.md) | the SQL functions, their conventions and error codes |
| [Models](models.md) | plugging in an embedder and an extractor |
| [Operations](operations.md) | workers, backfill, the queue, rebuilding, testing |
| [Benchmarks](benchmarks.md) | latency and retrieval quality |
| [Comparison](comparison.md) | mem0, Zep and plain pgvector, and their LoCoMo scores |
| [mempher and mem0](mem0-alternative.md) | when to pick which |
| [mempher and Zep](zep-alternative.md) | when to pick which |
| [Agent memory on PostgreSQL](postgres-agent-memory.md) | what pgvector alone leaves you to build |

The quick start and the usage example are in the
[README](https://github.com/gojargo/mempher#quick-start). The API reference is on
[pkg.go.dev](https://pkg.go.dev/github.com/gojargo/mempher).
