# Agent memory with PostgreSQL and pgvector

A table with a `vector` column is the usual first version of agent memory. It
works until the agent needs more than "the ten nearest messages". This page
lists what is left to build, and what mempher already does in the same
database.

## What pgvector alone leaves you to write

| Need | By hand | mempher |
| --- | --- | --- |
| Find a message by meaning | a `vector` column and an index | included |
| Find a message by an exact word, a name, a number | full text search, and a way to merge the two rankings | vectors and PostgreSQL full text, fused with reciprocal rank fusion |
| Know what is true now | nothing; old and new statements both match | facts extracted by a model, each with a validity window |
| Know what was true before | nothing | the old window is closed, not overwritten |
| "My sister" and "Anna" are one person | nothing | entities with aliases |
| Embed without slowing the write | your own queue and workers | a job queue in the database, leased with `FOR UPDATE SKIP LOCKED` |
| Change the embedding model | a migration you design | a backfill; the old vectors stay until the new ones exist |
| Fit a prompt | your own trimming | recall takes a token budget |
| Erase a user | your own deletes, in every table | one transaction, with every derived row |

## How mempher does it

Each message is stored as an episode in an append-only log. A background
worker embeds the episodes and asks a model to extract facts. One SQL call
searches the episodes by meaning and by words, reads the facts that are true
now, and returns both within a token budget.

The logic is SQL functions in a `mempher` schema. The Go package is a thin
client of them, plus the two things a database cannot do: calling an
embedding model and an extraction model.

## What it costs

On PostgreSQL 18 in a container on a laptop, with a scope of 1,000 episodes:
an append takes 0.45 ms and a recall across every channel 4.1 ms, before the
time your embedder takes for the query. The numbers and how to reproduce them
are in the [benchmarks](benchmarks.md).

## Requirements

PostgreSQL 18 or newer with the `vector`, `btree_gin` and `btree_gist`
extensions, and Go 1.26 or newer. Start with the
[README](https://github.com/gojargo/mempher#quick-start) and the [concepts](concepts.md).
