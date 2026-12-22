package mempher_test

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gojargo/mempher"
	"github.com/gojargo/mempher/internal/pgtest"
	"github.com/gojargo/mempher/memphertest"
	"github.com/gojargo/mempher/postgres"
)

// scaleDims is the width of the vectors at scale: that of a small real
// embedding model, since the size of a vector is most of what an index costs.
const scaleDims = 384

// TestRecallAtScale measures recall on a database far larger than one scope,
// which is the shape of a deployment: many users, each with their own memory,
// in one vector index. MEMPHER_SCALE sets it as scopes x episodes per scope:
//
//	MEMPHER_SCALE=1000x1000 go test -run '^TestRecallAtScale$' -v -timeout 6h .
//
// It reports how long seeding took, how large the tables are, and the latency
// of a recall of ten episodes from one scope, at the median and at the tail,
// with how many of those recalls came back full. That last number matters as
// much as the latency: a vector index searched under a scope filter can return
// fewer rows than asked for.
//
// The embedder is memphertest's, so the latency is the database's. The content
// is random words drawn with a Zipf distribution, so that scopes share their
// common vocabulary, as the memories of different users do.
func TestRecallAtScale(t *testing.T) {
	spec := os.Getenv("MEMPHER_SCALE")
	if spec == "" {
		t.Skip("set MEMPHER_SCALE to scopes x episodes, such as 1000x1000")
	}
	var scopes, perScope int
	if _, err := fmt.Sscanf(spec, "%dx%d", &scopes, &perScope); err != nil || scopes < 1 || perScope < 1 {
		t.Fatalf("MEMPHER_SCALE=%q is not scopes x episodes", spec)
	}

	pool := pgtest.Pool(t)
	ctx := t.Context()
	embedder := memphertest.NewEmbedder(scaleDims)
	if _, err := postgres.Migrate(ctx, pool, postgres.MigrateOptions{
		VectorDimensions: embedder.Dimensions(),
	}); err != nil {
		t.Fatalf("Migrate: %v", err)
	}
	store, err := postgres.New(ctx, pool)
	if err != nil {
		t.Fatalf("postgres.New: %v", err)
	}
	memory, err := mempher.New(mempher.Config{Store: store, Embedder: embedder})
	if err != nil {
		t.Fatalf("mempher.New: %v", err)
	}

	// Seed: appenders write whole scopes side by side while workers drain the
	// queue behind them, as in a deployment.
	const lanes = 8
	started := time.Now()
	var appenders sync.WaitGroup
	failed := make(chan error, 2*lanes)
	for lane := range lanes {
		appenders.Go(func() {
			words := newScaleWords(uint64(lane) + 1)
			for scope := lane; scope < scopes; scope += lanes {
				if err := seedScope(ctx, memory, scaleScope(scope), perScope, words); err != nil {
					failed <- err
					return
				}
			}
		})
	}
	appended := make(chan struct{})
	go func() { appenders.Wait(); close(appended) }()

	var workers sync.WaitGroup
	for lane := range lanes {
		workers.Go(func() {
			worker, err := mempher.NewWorker(mempher.WorkerConfig{
				Store: store, Embedder: embedder, Batch: 16,
				ID: mempher.WorkerID(fmt.Sprintf("scale-%d", lane)),
			})
			if err != nil {
				failed <- err
				return
			}
			for {
				drained, err := worker.DrainOnce(ctx)
				if err != nil {
					failed <- err
					return
				}
				if drained > 0 {
					continue
				}
				select {
				case <-appended:
					// One more look, for the jobs of the last appends.
					if again, err := worker.DrainOnce(ctx); err != nil || again == 0 {
						if err != nil {
							failed <- err
						}
						return
					}
				case <-time.After(50 * time.Millisecond):
				}
			}
		})
	}
	workers.Wait()
	select {
	case err := <-failed:
		t.Fatalf("seed: %v", err)
	default:
	}
	seeded := time.Since(started)

	var episodes, encodings, unfinished int
	var tableSize, annSize string
	if err := pool.QueryRow(ctx, `
		SELECT (SELECT count(*) FROM mempher.episodes),
		       (SELECT count(*) FROM mempher.episode_encodings),
		       (SELECT count(*) FROM mempher.jobs WHERE state <> 'done'),
		       pg_size_pretty(pg_total_relation_size('mempher.episodes')
		                      + pg_total_relation_size('mempher.episode_encodings')),
		       pg_size_pretty(pg_relation_size('mempher.episode_encodings_ann_idx'))`).
		Scan(&episodes, &encodings, &unfinished, &tableSize, &annSize); err != nil {
		t.Fatalf("count what was built: %v", err)
	}
	if encodings != scopes*perScope || unfinished != 0 {
		t.Fatalf("seeded %d episodes and %d encodings with %d jobs unfinished, want %d of each and none",
			episodes, encodings, unfinished, scopes*perScope)
	}
	if _, err := pool.Exec(ctx, "ANALYZE"); err != nil {
		t.Fatalf("ANALYZE: %v", err)
	}
	t.Logf("%d scopes of %d episodes: %d episodes, %d dimensions", scopes, perScope, episodes, scaleDims)
	t.Logf("seeded and encoded in %s, %.0f episodes per second",
		seeded.Round(time.Second), float64(episodes)/seeded.Seconds())
	t.Logf("episodes and encodings with their indexes: %s, of which the vector index: %s", tableSize, annSize)

	const limit = 10
	for _, run := range []struct {
		name     string
		channels []mempher.Channel
	}{
		{"all channels", nil},
		{"semantic only", []mempher.Channel{mempher.ChannelSemantic}},
		{"lexical only", []mempher.Channel{mempher.ChannelLexical}},
	} {
		const warm, measured = 200, 2000
		words := newScaleWords(99)
		pick := rand.New(rand.NewPCG(7, 7))
		took := make([]time.Duration, 0, measured)
		full := 0
		for i := range warm + measured {
			req := mempher.RecallRequest{
				Scope:    scaleScope(pick.IntN(scopes)),
				Query:    words.text(4),
				Limit:    limit,
				Channels: run.channels,
			}
			before := time.Now()
			got, err := memory.Recall(ctx, req)
			elapsed := time.Since(before)
			if err != nil {
				t.Fatalf("Recall: %v", err)
			}
			for _, report := range got.Channels {
				if report.Err != nil {
					t.Fatalf("Recall: the %s channel failed: %v", report.Channel, report.Err)
				}
			}
			if i < warm {
				continue
			}
			took = append(took, elapsed)
			if len(got.Episodes) >= min(limit, perScope) {
				full++
			}
		}
		slices.Sort(took)
		at := func(q float64) time.Duration {
			return took[min(len(took)-1, int(q*float64(len(took))))].Round(10 * time.Microsecond)
		}
		t.Logf("recall, %-13s  p50 %-9s p95 %-9s p99 %-9s full results %d of %d",
			run.name, at(0.50), at(0.95), at(0.99), full, len(took))
	}
}

func scaleScope(i int) mempher.ScopeID {
	return mempher.ScopeID(fmt.Sprintf("user:%06d", i))
}

// seedScope appends n episodes to one scope, in batches.
func seedScope(ctx context.Context, memory *mempher.Memory, scope mempher.ScopeID, n int, words *scaleWords) error {
	const batch = 64
	reqs := make([]mempher.AppendRequest, 0, batch)
	for done := 0; done < n; done += len(reqs) {
		reqs = reqs[:0]
		for range min(batch, n-done) {
			reqs = append(reqs, mempher.AppendRequest{
				Scope: scope, Content: words.text(20), Role: mempher.RoleUser, Source: "scale",
			})
		}
		if _, err := memory.AppendBatch(ctx, reqs); err != nil {
			return fmt.Errorf("append to %s: %w", scope, err)
		}
	}
	return nil
}

// scaleWords draws text from a vocabulary of twenty thousand words with a Zipf
// distribution: a few words are in most episodes and most words are in few.
type scaleWords struct {
	zipf *rand.Zipf
}

func newScaleWords(seed uint64) *scaleWords {
	return &scaleWords{zipf: rand.NewZipf(rand.New(rand.NewPCG(seed, seed)), 1.1, 4, 19999)}
}

func (w *scaleWords) text(n int) string {
	var b strings.Builder
	for i := range n {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "w%d", w.zipf.Uint64())
	}
	return b.String()
}
