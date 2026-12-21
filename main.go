package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"time"

	"charm.land/glamour/v2"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
	"github.com/cercova-studios/swe-term/internal/config"
	"github.com/cercova-studios/swe-term/internal/provider/mock"
	openaiprovider "github.com/cercova-studios/swe-term/internal/provider/openai"
	"github.com/cercova-studios/swe-term/internal/sandbox"
	"github.com/cercova-studios/swe-term/internal/telemetry"
	"github.com/cercova-studios/swe-term/internal/tui"
)

// version labels telemetry resources. It is not read from build info because
// nothing else in the repository reports a version yet; when a release
// process exists this should come from it.
const version = "0.0.0-dev"

func main() {
	res, err := config.Load(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(2)
	}
	if res.Help {
		return
	}

	// Tracing is off unless an OTLP endpoint is configured, so this is a no-op
	// for an ordinary local run. A misconfigured endpoint is reported and
	// fatal rather than ignored: a run that believes it is traced and is not
	// is the reassuring falsehood ARCHITECTURE.md §10 invariant 12 forbids.
	shutdownTracing, err := telemetry.Setup(context.Background(), version)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(2)
	}
	code := run(res)
	flushTracing(shutdownTracing)
	os.Exit(code)
}

func run(res config.Result) (code int) {
	var log *telemetry.AgentLog
	if res.TracePath != "" {
		var err error
		log, err = telemetry.OpenAgentLog(res.TracePath)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 2
		}
		defer func() {
			if err := log.Close(); err != nil {
				fmt.Fprintln(os.Stderr, "incomplete agent trace:", err)
				code = 1
			}
		}()
	}
	var session *sandbox.Session
	if res.Agent {
		var err error
		session, err = sandbox.Open(sandbox.Podman{})
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 2
		}
		defer func() {
			if err := session.Close(); err != nil {
				fmt.Fprintln(os.Stderr, err)
				code = 1
			}
		}()
	}
	create := func(cfg config.Config) (core.Provider, error) {
		p, err := newProvider(cfg)
		if err != nil {
			return nil, err
		}
		p = telemetry.WrapProvider(p, cfg.Provider)
		if session != nil {
			agent := agent.Agent{
				Provider: p,
				Tools:    []core.ToolDefinition{sandbox.Shell, sandbox.ReadOutput},
				MaxTurns: res.Turns,
				Dispatch: session.Dispatch,
			}
			if log != nil {
				agent.BeginPrompt = log.BeginPrompt
			}
			p = agent
		}
		return p, nil
	}
	provider, perr := create(res.Config)

	if res.Query == "" {
		if err := tui.Run(tui.Options{
			Result:      res,
			Provider:    provider,
			ProviderErr: perr,
			LoadArgs:    os.Args[1:],
			NewProvider: create,
		}); err != nil {
			fmt.Fprintf(os.Stderr, "%v\n", err)
			return 1
		}
		return 0
	}
	if perr != nil {
		fmt.Fprintf(os.Stderr, "%v\n", perr)
		return 2
	}
	if err := runOnce(os.Stdout, provider, res); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	return 0
}

// flushTracing exists because os.Exit does not run deferred functions, so
// every exit path that reports a failure has to flush the spans describing it
// before the process dies.
func flushTracing(shutdown func(context.Context) error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := shutdown(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "telemetry: flush failed: %v\n", err)
	}
}

// runOnce takes its writer so the one-shot path is drivable end to end in a
// test; main passes os.Stdout. ARCHITECTURE.md §11 asks user-journey tests to
// assert observable behaviour, which means the rendered bytes have to be
// reachable without redirecting the process's stdout.
func runOnce(w io.Writer, provider core.Provider, res config.Result) error {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt)
	defer cancel()
	ch, err := provider.Stream(ctx, core.StreamRequest{
		Messages:  []core.Message{{Role: core.RoleUser, Content: res.Query}},
		Model:     res.Config.Model,
		Reasoning: res.Config.Reasoning,
	})
	if err != nil {
		return err
	}
	var usage core.UsageTotals
	response, err := core.ObserveResponse(ch, func(event core.StreamEvent) {
		switch event.Kind {
		case core.EventStep:
			if event.Recovered {
				fmt.Fprintln(os.Stderr, "recovering", event.Call.Display())
				break
			}
			usage.Add(event.Usage)
			fmt.Fprintf(os.Stderr, "[%d] requested %s\n", usage.Turns, event.Call.Display())
		case core.EventProgress:
			fmt.Fprintln(os.Stderr, event.Text)
		}
	})
	if res.Agent {
		if err == nil {
			usage.Add(response.Usage)
		}
		cost := "unknown"
		if err == nil && usage.CostKnown {
			cost = fmt.Sprintf("$%.5f", usage.CostUSD)
		}
		fmt.Fprintf(os.Stderr, "%s · %d completed calls · %d tokens · %s\n", res.Config.Model, usage.Turns, usage.TotalTokens, cost)
	}
	if err != nil {
		return err
	}
	out, err := glamour.Render(response.Text, "dark")
	if err != nil {
		return err
	}
	if !strings.HasSuffix(out, "\n") {
		out += "\n"
	}
	_, err = fmt.Fprint(w, out)
	return err
}

func newProvider(cfg config.Config) (core.Provider, error) {
	switch cfg.Provider {
	case openaiprovider.Name:
		if cfg.EnvKey == "" {
			return nil, fmt.Errorf("config: provider %s is missing env_key", cfg.Provider)
		}
		key := os.Getenv(cfg.EnvKey)
		if key == "" {
			return nil, fmt.Errorf("%s is not set", cfg.EnvKey)
		}
		return openaiprovider.New(key, cfg.Model), nil
	case mock.Name:
		return &mock.Provider{
			Text:  "mock response",
			Model: cfg.Model,
			Usage: core.Usage{
				Model:        cfg.Model,
				Reasoning:    cfg.Reasoning,
				InputTokens:  8,
				OutputTokens: 2,
				TotalTokens:  10,
			},
		}, nil
	default:
		return nil, fmt.Errorf("config: unknown provider %q", cfg.Provider)
	}
}
