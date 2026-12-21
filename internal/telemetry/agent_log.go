package telemetry

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"sync"
	"time"

	"github.com/cercova-studios/swe-term/core"
)

// AgentLog records diagnostics. The control journal owns recovery.
type AgentLog struct {
	mu      sync.Mutex
	file    *os.File
	encoder *json.Encoder
	err     error
	prompts int
}

func OpenAgentLog(path string) (*AgentLog, error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return nil, err
	}
	return &AgentLog{file: f, encoder: json.NewEncoder(f)}, nil
}

func (l *AgentLog) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.encoder = nil
	return errors.Join(l.err, l.file.Close())
}

// Never serialize a stream event directly. It can contain arbitrary user,
// model or tool text, even in fields like model name and error details.
type entry struct {
	Prompt  int              `json:"prompt"`
	Event   string           `json:"event"`
	Elapsed int64            `json:"elapsed_ms"`
	Model   string           `json:"model,omitempty"`
	Effort  string           `json:"effort,omitempty"`
	Tool    string           `json:"tool,omitempty"`
	Outcome core.ToolOutcome `json:"outcome,omitempty"`
	Usage   *counts          `json:"usage,omitempty"`
}
type counts struct {
	Input     int64    `json:"uncached_input"`
	Cached    int64    `json:"cached_input"`
	Written   int64    `json:"cache_write"`
	Output    int64    `json:"output"`
	Reasoning int64    `json:"reasoning"`
	Cost      *float64 `json:"cost_usd"`
}

func (l *AgentLog) write(e entry) {
	if l.err == nil && l.encoder != nil {
		l.err = l.encoder.Encode(e)
	}
}

func (l *AgentLog) BeginPrompt(ctx context.Context, req core.StreamRequest) func(core.StreamEvent) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.prompts++
	id := l.prompts
	start := time.Now()
	first := entry{Prompt: id, Event: "start"}
	if req.Model == "gpt-6.3-astra" {
		first.Model = req.Model
	}
	switch req.Reasoning {
	case "low", "medium", "high", "xhigh", "max":
		first.Effort = req.Reasoning
	}
	l.write(first)
	return func(ev core.StreamEvent) {
		if ev.Kind == core.EventText {
			return
		}
		e := describe(ev)
		if e.Event == "" {
			return
		}
		if ev.Kind == core.EventError && ctx.Err() == context.Canceled {
			e.Event = "cancelled"
		}
		e.Prompt = id
		e.Elapsed = time.Since(start).Milliseconds()
		l.mu.Lock()
		defer l.mu.Unlock()
		l.write(e)
	}
}

func describe(ev core.StreamEvent) entry {
	switch ev.Kind {
	case core.EventStep, core.EventComplete:
		u := ev.Usage
		e := entry{Event: "complete", Usage: &counts{u.InputTokens, u.CachedInputTokens, u.CacheWriteTokens, u.OutputTokens, u.ReasoningTokens, u.CostUSD}}
		if ev.Kind == core.EventStep {
			e.Event = "requested"
			if ev.Recovered {
				e.Event = "recovering"
				e.Usage = nil
			}
			if ev.Call != nil && (ev.Call.Name == "shell" || ev.Call.Name == "read_output") {
				e.Tool = ev.Call.Name
			}
		}
		return e
	case core.EventProgress:
		result := core.ToolResult{Outcome: core.ToolOutcome(ev.Text)}
		if result.Valid() || result.Outcome == core.ToolOutcomeTruncated {
			return entry{Event: "result", Outcome: result.Outcome}
		}
	case core.EventError:
		return entry{Event: "failed"}
	}
	return entry{}
}
