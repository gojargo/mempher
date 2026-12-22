# Benchmarks

## Speed

PostgreSQL 18 in a container on a developer laptop, a scope of 1,000 episodes,
and an embedder that costs microseconds so the numbers are mempher's own.

| | per operation | per episode |
| --- | --- | --- |
| `Append` | 0.45 ms | 0.45 ms |
| `AppendBatch`, 8 | 1.2 ms | 0.16 ms |
| `AppendBatch`, 32 | 2.2 ms | 0.07 ms |
| `AppendBatch`, 64 | 3.3 ms | 0.05 ms |
| `Recall`, all channels | 4.1 ms | |
| `Recall`, semantic only | 2.5 ms | |
| `Recall`, lexical only | 1.1 ms | |
| `Recall`, with facts | 4.3 ms | |

A single durable append is mostly one WAL fsync. A batch shares one round trip
and one commit, and is also one encode job, so one embedding call.

Your embedder adds its latency to `Recall` and nothing to an append, because
the write path makes no model call. Reproduce with `make bench`.

### At scale

A deployment is many scopes in one database, so recall was also measured on
larger ones. PostgreSQL 18 in a pod limited to 2 CPUs and 5 GiB, with 2 GB of
shared buffers; vectors of 384 dimensions; a recall of 10 episodes from one
scope picked at random, 2,000 times.

| Scopes | Episodes each | Episodes in all | Recall, p50 | p99 | Semantic only, p50 | Lexical only, p50 |
| --- | --- | --- | --- | --- | --- | --- |
| 200 | 1,000 | 200,000 | 5.3 ms | 10 ms | 3.2 ms | 2.7 ms |
| 1,000 | 1,000 | 1,000,000 | 8.6 ms | 173 ms | 3.9 ms | 3.0 ms |
| 20 | 10,000 | 200,000 | 42 ms | 63 ms | 27 ms | 19 ms |
| 2 | 100,000 | 200,000 | 139 ms | 308 ms | 5.2 ms | 132 ms |

What the runs show:

- The median follows the size of the scope, not of the database. Five times
  the episodes in five times the scopes moves it from 5.3 ms to 8.6 ms.
- The tail follows memory. A million episodes with their indexes are 4.7 GB,
  2 GB of it the vector index, which is more than this pod could cache: the
  95th percentile there is 144 ms, against 7 ms when everything fits.
- A scope of 10,000 episodes is the slow case for the semantic channel. The
  planner reads the vector index and filters it to the scope, at 27 ms; a
  scope of 1,000 is scanned exactly, and a scope that is half the database
  suits the index, at 5 ms. Scanning the 10,000 exactly instead was measured
  at 26 ms against 22 ms for the index, so the plan was left alone.
- The lexical channel ranked every episode of the scope that shares a word
  with the question, so it grew with the scope: 132 ms at 100,000 episodes.
  Matching took a tenth of that, and ranking by cover density the rest.
- Seeding ran at about 500 episodes per second, appended and embedded, most
  of it building the vector index.

The table is of the first schema. Its second migration ranks the lexical
channel in two stages: word frequency keeps the 1,000 best matches, and cover
density orders those. A scope where no more than 1,000 episodes match is
ranked as before. Measured again on the same pod:

| Scopes | Episodes each | Recall, p50 | p99 | Lexical only, p50 |
| --- | --- | --- | --- | --- |
| 2 | 100,000 | 148 ms, then 55 ms | 317 ms, then 101 ms | 138 ms, then 51 ms |
| 20 | 10,000 | 34 ms, then 38 ms | 61 ms, then 80 ms | 14 ms, then 12 ms |

The smaller scope moved by what the node's other work moves it: its semantic
channel, which did not change, went from 19 ms to 32 ms in the same two runs.

The vectors come from the test embedder and the text is random words drawn
with a Zipf distribution. Vectors from a real model cluster differently, and
the vector index may behave better or worse on them. Reproduce with
`MEMPHER_SCALE=1000x1000 go test -run '^TestRecallAtScale$' -v -timeout 6h .`

## Retrieval quality

[LongMemEval](https://github.com/xiaowu0162/LongMemEval): 500 questions, each
with its own haystack of about 50 sessions and 490 turns, 246,930 episodes in
all, and a median of 2 turns per question that carry the answer.

| k=10, 479 questions scored | hit@10 | recall@10 | nDCG@10 | MRR |
| --- | --- | --- | --- | --- |
| lexical alone | 0.384 | 0.313 | 0.166 | 0.123 |
| semantic alone | 0.850 | 0.727 | 0.513 | 0.495 |
| both, fused (the default) | 0.871 | 0.743 | 0.482 | 0.425 |

Fused, by question type:

| | hit@10 | | hit@10 |
| --- | --- | --- | --- |
| single-session-assistant | 1.000 | multi-session | 0.872 |
| knowledge-update | 0.972 | temporal-reasoning | 0.773 |
| single-session-user | 0.922 | single-session-preference | 0.700 |

The embedder is `all-MiniLM-L6-v2`, 384 dimensions, running locally. Recall
latency across both channels was 23 ms at p50, most of it the query embedding.

The fusion defaults (`DefaultLexicalWeight`, `DefaultFusionK`) come from a
grid search on this benchmark. The weight matters; the constant barely does.

### What this measures

Retrieval, not question answering. The benchmark marks the turns that hold an
answer, and an episode is a turn, so the labels line up exactly and no LLM
judge is needed. These numbers are not comparable to the end-to-end accuracy
figures usually quoted for LongMemEval, which mostly measure the model that
reads the context.

The fact channel and entity resolution are measured end to end below.

Reproduce with `make eval LONGMEMEVAL=/path/to/longmemeval_s`. The harness is
[`mempher/eval`](https://pkg.go.dev/github.com/gojargo/mempher/eval).

## End-to-end answers

[LoCoMo](https://github.com/snap-research/locomo): 10 long conversations
between two people, 5,882 turns in all, and 1,540 questions (the adversarial
category is left out, as is usual). For each question mempher recalls, a model
writes an answer from what came back, and a second model judges the answer
against the expected one. The judge is told to accept other wording and other
date formats, and to require the same answer.

### OpenAI models

| Recall returns | accuracy | single-hop | temporal | multi-hop | open-domain | context |
| --- | --- | --- | --- | --- | --- | --- |
| episodes | 0.708 | 0.810 | 0.670 | 0.532 | 0.469 | 450 tokens |
| episodes and facts (the default) | 0.734 | 0.832 | 0.692 | 0.578 | 0.469 | 887 tokens |
| facts | 0.331 | 0.366 | 0.259 | 0.319 | 0.292 | 437 tokens |

| | |
| --- | --- |
| Extractor | `gpt-4o-mini`, up to 64 assertions per extraction |
| Embedder | `text-embedding-3-small`, 1536 dimensions |
| Answers | `gpt-4o-mini` |
| Judge | `gpt-4o` |
| Recall | 10 episodes, 32 facts, no token budget |

- The extractor kept 949 facts, and every extraction job succeeded.
- The labelled evidence came back for 79% of questions. With it, 81% of
  answers were right; without it, 47% with facts and 31% without.
- The run took 38 minutes. [Comparison](comparison.md) puts it next to the
  figures published for other systems.

### Graded with Zep's prompts

The answer and grader prompts of Zep's LoCoMo harness, with `gpt-4o-mini` for
extraction, answers and grading, and `text-embedding-3-small`. One ingestion,
measured at three recall sizes. Context is counted with tiktoken.

| Recall returns | accuracy | single-hop | temporal | multi-hop | open-domain | context |
| --- | --- | --- | --- | --- | --- | --- |
| 5 episodes, 8 facts | 0.764 | 0.839 | 0.704 | 0.649 | 0.635 | 497 tokens |
| 10 episodes, 32 facts | 0.793 | 0.881 | 0.673 | 0.699 | 0.698 | 1,278 tokens |
| 20 episodes, 32 facts | 0.806 | 0.905 | 0.642 | 0.748 | 0.667 | 1,796 tokens |

- The extractor kept 965 facts, and every extraction job succeeded. The run
  took 25 minutes.
- More context helps multi-hop and single-hop questions and hurts temporal
  ones, which fall from 0.704 to 0.642.
- [Comparison](comparison.md) sets these beside Zep's published runs.

Reproduce with `make qa LOCOMO=/path/to/locomo10.json QA_PROTOCOL=zep
QA_ANSWER_MODEL=gpt-4o-mini QA_JUDGE_MODEL=gpt-4o-mini
QA_EXTRACT_MODEL=gpt-4o-mini QA_EMBED_MODEL=text-embedding-3-small
QA_EMBED_DIMS=1536 QA_MAX_ASSERTIONS=64 QA_SIZES=5:8,10:32,20:32` and
`QA_URL`, `QA_API_KEY`.

#### Five runs, and the dates of excerpts

A second ingestion, a month later, was answered and graded five times at each
size (`QA_RUNS=5`), and five more times with two sentences added ahead of the
context (`QA_DATE_NOTE=1`). Zep's prompt tells the model that a timestamp is
when an event happened. That holds for the facts of Zep's graph and not for a
message, so the note says that an excerpt's date is when it was sent, and that
"yesterday" counts back from it.

| Recall returns | Date note | accuracy, mean of 5 | standard deviation | single-hop | temporal | multi-hop | open-domain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 episodes, 8 facts | no | 0.754 | 0.002 | 0.839 | 0.692 | 0.629 | 0.575 |
| 5 episodes, 8 facts | yes | 0.759 | 0.002 | 0.839 | 0.708 | 0.644 | 0.573 |
| 10 episodes, 32 facts | no | 0.787 | 0.004 | 0.873 | 0.669 | 0.711 | 0.652 |
| 10 episodes, 32 facts | yes | 0.796 | 0.003 | 0.874 | 0.705 | 0.711 | 0.660 |
| 20 episodes, 32 facts | no | 0.809 | 0.003 | 0.899 | 0.682 | 0.740 | 0.650 |
| 20 episodes, 32 facts | yes | 0.818 | 0.001 | 0.904 | 0.705 | 0.742 | 0.671 |

- Answering and grading again moves the accuracy by 0.1 to 0.4 point. A new
  ingestion moves it more: the single run above and the means here differ by
  up to a point at the same size, from what the extractor kept (978 facts this
  time).
- The note is worth 0.5 to 0.9 point, nearly all of it on temporal questions,
  which no longer fall as the context grows. It adds about 60 tokens to the
  context sizes above.
- Temporal and open-domain questions remain the weakest: 0.705 and 0.671 at
  the largest size.

Those facts were dated by revision 3 of the extraction prompt, which had "I
lost my job yesterday", said on 20 January, become a fact since 20 January.
Revision 4 counts a relative date from the episode that says it and writes the
date into the statement: "Jon lost his job as a banker on 19 January 2023",
since 19 January. One ingestion with it, answered twice at each size:

| Recall returns | Date note | accuracy, mean of 2 | temporal |
| --- | --- | --- | --- |
| 5 episodes, 8 facts | no | 0.754 | 0.698 |
| 5 episodes, 8 facts | yes | 0.765 | 0.729 |
| 10 episodes, 32 facts | no | 0.788 | 0.676 |
| 10 episodes, 32 facts | yes | 0.800 | 0.720 |
| 20 episodes, 32 facts | no | 0.811 | 0.678 |
| 20 episodes, 32 facts | yes | 0.828 | 0.709 |

The extractor kept 1,016 facts. The gain over revision 3 is at most a point
and shows only with the note, which is within what one ingestion differs
from another, so the benchmark does not establish it. The dates themselves
are what changed: of the facts recalled at the largest size, 68 state a day
or a month, against 12 before.

### Mistral models

| Recall returns | accuracy | single-hop | temporal | multi-hop | open-domain | context |
| --- | --- | --- | --- | --- | --- | --- |
| episodes | 0.644 | 0.753 | 0.642 | 0.390 | 0.438 | 400 tokens |
| episodes and facts (the default) | 0.686 | 0.803 | 0.664 | 0.426 | 0.510 | 808 tokens |
| facts | 0.253 | 0.257 | 0.240 | 0.241 | 0.302 | 408 tokens |

Questions per category: 841 single-hop, 321 temporal, 282 multi-hop, 96
open-domain.

The setup:

| | |
| --- | --- |
| Extractor | `mistral-small-latest`, up to 64 assertions per extraction |
| Embedder | `mistral-embed`, 1024 dimensions |
| Answers | `mistral-small-latest` |
| Judge | `mistral-medium-latest` |
| Recall | 10 episodes, 32 facts, no token budget |

What the run shows:

- Facts add 4 points on top of episodes, for 400 more tokens of context.
- Facts alone are not enough. The extractor kept 861 facts from 5,882 turns,
  and 32 of them are returned per question.
- Retrieval is the larger share of the misses. The labelled evidence came back
  for 77% of questions. With it, 78% of answers were right; without it, 39%.
- The context is small. Ten short turns is 400 tokens. A larger limit would
  raise the evidence rate; it was not measured.
- Run to run, the same configuration moves by about half a point: an earlier
  run of the same setup scored 0.638, 0.691 and 0.263.

What the run found, and what was done about it:

- In an earlier run the extractor declared the two speakers of one
  conversation to be the same entity, and their facts were merged. An alias
  from an extraction now needs a confidence of 0.9 and never merges two
  entities that both have facts. In the run above every conversation kept its
  two speakers apart, and the aliases declared were nicknames (Cal, Deb, Mel,
  Jo).
- In that earlier run 7 of 95 extraction jobs died because the model restated
  a claim the scope already held over a different window. The stored window
  now stands and the job succeeds.
- In the run above 4 of 95 extraction jobs still died, because the model gave
  one claim two overlapping windows in a single answer. Those turns, about 4%,
  have no facts in these numbers. The extractor now keeps the first window and
  drops the other; that change is not in the numbers.

These numbers move with the four models above and with the judge's wording.
They are not comparable to figures published for other systems, which use
other models and other judge prompts.

Reproduce with `make qa LOCOMO=/path/to/locomo10.json` and the `QA_*`
variables described in
[`eval/qa_run_test.go`](https://github.com/gojargo/mempher/blob/main/eval/qa_run_test.go). The run takes about an hour
at 5 requests per second.
