// The harness: labelled questions in, scored retrieval out.

package eval

import (
	"context"
	"fmt"
	"iter"
	"time"

	"github.com/gojargo/mempher"
)

// Question is one labelled retrieval task.
type Question struct {
	// ID names the question, and names the scope its haystack is ingested
	// into.
	ID string
	// Type is the benchmark's own category, kept so that a summary can be
	// broken down by it. A number that is good overall and bad on one category
	// is the interesting case, and an average hides it.
	Type string
	// Scope, when set, names the haystack. Consecutive questions with the
	// same Scope are asked of one haystack, which [RunQA] ingests once: a
	// benchmark that asks two hundred questions of one conversation would
	// otherwise pay for its extraction two hundred times. [Run] and [RunL1]
	// ignore it and give every question a scope of its own.
	Scope string
	// Query is what to recall with.
	Query string
	// Answer is what the benchmark expects, when it says. Used by [RunL1],
	// which has no ranking to score and must fall back on whether the claim
	// came out at all.
	Answer string
	// Grading is what a judge is told about this question beyond the general
	// rule, in the benchmark's own terms: that an off-by-one day count is
	// acceptable, that the expected answer is a rubric, that the right answer
	// is to decline. Used by [RunQA] only.
	Grading string
	// Rubric, when set, grades the answer in place of [Question.Answer]: a
	// judge scores each item 0, 0.5 or 1 on its own, and the question scores
	// their mean. BEAM is graded this way. Used by [RunQA] only.
	Rubric []string
	// Asked is when the question was put. It is recorded rather than applied:
	// see [Config.BoundByQuestionTime].
	Asked time.Time
	// Haystack is everything the scope holds, in the order it was recorded.
	Haystack []mempher.AppendRequest
	// Relevant indexes Haystack: the episodes that actually carry the answer.
	//
	// Indices rather than ids because the ids do not exist until the haystack
	// is ingested. Sequence numbers are allocated densely from 1 in append
	// order, so a returned episode's Seq-1 is its index here.
	Relevant []int
}

// Dataset is a labelled corpus.
type Dataset struct {
	// Name identifies it in a [Summary].
	Name string
	// Instructions is what an extractor should be told about this corpus,
	// for [extract.Options.Instructions]: who is speaking, when that is not
	// an agent and the person it serves. Empty when there is nothing to say.
	Instructions string
	// AnswerStyle tells the model writing answers what form an answer takes,
	// in place of the default: the shortest answer that is complete. Used by
	// [RunQA] only.
	AnswerStyle string
	// Questions yields one question at a time.
	//
	// An iterator rather than a slice because a benchmark haystack runs to
	// hundreds of megabytes, and holding all of it at once costs more than
	// reading the file again would.
	Questions iter.Seq2[Question, error]
}

// Config assembles a run.
type Config struct {
	// Memory is what gets measured. Required.
	Memory *mempher.Memory
	// Store is used to erase each scope once its question has been scored, so
	// a run leaves the database as it found it. Optional: nil keeps every
	// scope, which is what to do when a failure needs looking at afterwards.
	Store mempher.Store
	// Worker, when set, drains the queue after ingesting each haystack so that
	// the semantic and fact channels have something to answer with. Nil leaves
	// projections unbuilt, which is a lexical-only run.
	Worker *mempher.Worker
	// Variants are the configurations to score, each summarised separately.
	// Empty means one: whatever [Config.Memory] does by default.
	//
	// They share one ingestion, which is the point. Encoding a corpus is the
	// expensive half of a run by a wide margin -- an hour of CPU for
	// LongMemEval -- so comparing five configurations by running five times
	// would embed the same quarter of a million episodes five times over.
	Variants []Variant
	// Limit is how many episodes recall returns, and the k in every metric.
	// Zero means [DefaultLimit].
	Limit int
	// BoundByQuestionTime applies [Question.Asked] as an event-time upper
	// bound, so that nothing dated after the question can answer it.
	//
	// Off by default, and the default is the honest one. In LongMemEval 6% of
	// haystack sessions are dated after the question they accompany, so
	// switching this on deletes a slice of the distractors and flatters the
	// result -- while also hiding the evidence for 43 of the 500 questions,
	// which depresses it. Neither effect is what the number is supposed to
	// describe, so the measurement is taken over the whole haystack.
	BoundByQuestionTime bool
	// Progress, when set, is called after each question. It exists because a
	// full run takes minutes and a silent one is indistinguishable from a
	// hung one.
	Progress func(done int, last Result)
}

// Variant is one configuration to score.
//
// It carries a [mempher.Memory] of its own so that two variants can differ by
// something other than channels -- fusion weights, a token budget, a default
// limit. A nil Memory uses [Config.Memory]. They must share a [mempher.Store],
// or the second variant will search a scope the first never wrote to.
type Variant struct {
	// Name identifies the variant in its [Summary].
	Name string
	// Channels selects which channels to run. Empty means the Memory's own
	// default.
	Channels []mempher.Channel
	// Memory overrides [Config.Memory] for this variant alone.
	Memory *mempher.Memory
	// Limit and FactLimit, when positive, override how many episodes and
	// facts recall returns for this variant alone, so that one ingestion can
	// be measured at several context sizes. Used by [RunQA] only.
	Limit     int
	FactLimit int
	// ContextNote, when set, follows the lines that introduce the recalled
	// context under [ProtocolZep], so that one ingestion can be answered with
	// and without it. Used by [RunQA] only.
	ContextNote string
}

// DefaultLimit is the k used when [Config.Limit] is zero. It matches
// [mempher.DefaultRecallLimit], so the measured number describes what a caller
// who set nothing would have got.
const DefaultLimit = mempher.DefaultRecallLimit

// Result is what one question scored.
type Result struct {
	// ID and Type identify the question.
	ID   string
	Type string
	// Relevant is how many episodes carried the answer, and Returned is how
	// many episodes recall gave back.
	Relevant int
	Returned int
	// Hit reports that at least one relevant episode came back. It is the
	// number that matters most: an agent needs the evidence in its context,
	// not all of it.
	Hit bool
	// Recall is the fraction of relevant episodes returned.
	Recall float64
	// ReciprocalRank is 1/rank of the first relevant episode, or zero if none
	// came back.
	ReciprocalRank float64
	// NDCG is normalised discounted cumulative gain over the returned
	// ranking, with binary relevance.
	NDCG float64
	// Channels is what each channel contributed, so a bad score can be told
	// apart from a broken channel.
	Channels []mempher.ChannelReport
	// Ingest is how long writing the haystack took, and Latency how long the
	// recall itself took.
	Ingest  time.Duration
	Latency time.Duration
}

// Run ingests each question's haystack, recalls against it, and scores what
// came back.
//
// Every question gets a scope of its own, named for it, so that one question's
// haystack can never answer another's. A question with no relevant episodes --
// an abstention case, where the right answer is that the memory holds nothing --
// is skipped rather than scored, because recall has no target to hit and any
// number for it would be arbitrary.
func Run(ctx context.Context, cfg Config, ds Dataset) ([]Summary, error) {
	if cfg.Memory == nil {
		return nil, fmt.Errorf("eval: run: Memory is required: %w", mempher.ErrInvalidConfig)
	}
	limit := cfg.Limit
	if limit == 0 {
		limit = DefaultLimit
	}
	variants := cfg.Variants
	if len(variants) == 0 {
		variants = []Variant{{Name: "default"}}
	}
	for i := range variants {
		if variants[i].Memory == nil {
			variants[i].Memory = cfg.Memory
		}
	}

	summaries := make([]Summary, len(variants))
	for i, variant := range variants {
		summaries[i] = Summary{
			Dataset:  ds.Name,
			Variant:  variant.Name,
			Channels: variant.Channels,
			Limit:    limit,
			ByType:   map[string]*TypeSummary{},
		}
	}

	for question, err := range ds.Questions {
		if err != nil {
			return nil, err
		}
		if len(question.Relevant) == 0 {
			for i := range summaries {
				summaries[i].Skipped++
			}
			continue
		}
		results, err := run(ctx, cfg, question, limit, variants)
		if err != nil {
			return nil, err
		}
		for i := range results {
			summaries[i].add(results[i])
		}
		if cfg.Progress != nil {
			cfg.Progress(summaries[0].Questions, results[0])
		}
	}
	for i := range summaries {
		summaries[i].finish()
	}
	return summaries, nil
}

func run(
	ctx context.Context,
	cfg Config,
	q Question,
	limit int,
	variants []Variant,
) ([]Result, error) {
	scope := mempher.ScopeID("eval:" + q.ID)

	started := time.Now()
	if err := ingest(ctx, cfg.Memory, scope, q.Haystack); err != nil {
		return nil, fmt.Errorf("eval: %s: ingest: %w", q.ID, err)
	}
	if cfg.Worker != nil {
		if err := drain(ctx, cfg.Worker); err != nil {
			return nil, fmt.Errorf("eval: %s: drain: %w", q.ID, err)
		}
	}
	ingested := time.Since(started)

	results := make([]Result, len(variants))
	for i, variant := range variants {
		request := mempher.RecallRequest{
			Scope:    scope,
			Query:    q.Query,
			Channels: variant.Channels,
			Limit:    limit,
		}
		if cfg.BoundByQuestionTime {
			request.OccurredTo = q.Asked
		}
		recalledAt := time.Now()
		recollection, err := variant.Memory.Recall(ctx, request)
		if err != nil {
			return nil, fmt.Errorf("eval: %s: recall %s: %w", q.ID, variant.Name, err)
		}
		results[i] = score(q, recollection, limit)
		results[i].Channels = recollection.Channels
		results[i].Latency = time.Since(recalledAt)
		// Charged to the first set only, so that a total stays a total rather
		// than the same ingestion counted once per set.
		if i == 0 {
			results[i].Ingest = ingested
		}
	}

	if cfg.Store != nil {
		if _, err := cfg.Store.Forget(ctx, mempher.ForgetRequest{Scope: scope}); err != nil {
			return nil, fmt.Errorf("eval: %s: erase the scope: %w", q.ID, err)
		}
	}
	return results, nil
}

// ingestBatchBytes bounds the content of one append batch, beside the bound on
// its length. A batch is one extraction prompt, and sixty-four turns of an
// assistant pasting code would make a prompt larger than the extractor sends.
const ingestBatchBytes = 96 << 10

// ingest writes the haystack in batches of at most [mempher.MaxAppendBatch]
// episodes and [ingestBatchBytes] of content, which is both faster than one at
// a time and closer to how a real import would do it. An episode larger than
// the byte bound is a batch of its own.
func ingest(
	ctx context.Context,
	mem *mempher.Memory,
	scope mempher.ScopeID,
	haystack []mempher.AppendRequest,
) error {
	var (
		batch []mempher.AppendRequest
		bytes int
	)
	flush := func() error {
		if len(batch) == 0 {
			return nil
		}
		_, err := mem.AppendBatch(ctx, batch)
		batch, bytes = nil, 0
		return err
	}
	for _, req := range haystack {
		if len(batch) == mempher.MaxAppendBatch ||
			(len(batch) > 0 && bytes+len(req.Content) > ingestBatchBytes) {
			if err := flush(); err != nil {
				return err
			}
		}
		req.Scope = scope
		batch = append(batch, req)
		bytes += len(req.Content)
	}
	return flush()
}

// maxDrainPasses bounds the drain loop. A job that fails is not re-leased until
// its backoff expires, so the loop ends on its own; this only stops a bug from
// turning a benchmark into a spin.
const maxDrainPasses = 1000

// drain empties the queue, rather than running the single batch DrainOnce
// claims. One haystack is several hundred episodes and therefore several encode
// jobs, so a single pass would leave most of them unencoded and quietly measure
// a semantic channel that had nothing to search.
func drain(ctx context.Context, worker *mempher.Worker) error {
	for range maxDrainPasses {
		done, err := worker.DrainOnce(ctx)
		if err != nil {
			return err
		}
		if done == 0 {
			return nil
		}
	}
	return fmt.Errorf("eval: the queue did not empty in %d passes", maxDrainPasses)
}
