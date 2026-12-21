package sandbox

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/cercova-studios/swe-term/core"

	"github.com/cercova-studios/swe-term/agent"
)

var ReadOutput = core.ToolDefinition{
	Name:        "read_output",
	Description: "Read the next 4096 bytes of a saved shell output by Artifact.ID and byte offset, starting at 4096 after the preview. Use plain integer digits for offset, without a decimal point or exponent.",
	Schema:      json.RawMessage(`{"type":"object","properties":{"id":{"type":"string"},"offset":{"type":"integer","minimum":0}},"required":["id","offset"],"additionalProperties":false}`),
}

func (s *Session) saveOutput(data []byte) (*core.ArtifactHandle, error) {
	id := rand.Text()
	if err := os.WriteFile(filepath.Join(s.dir, id), data, 0600); err != nil {
		return nil, err
	}
	handle := core.ArtifactHandle{ID: id, URI: "artifact:" + id, SHA256: fmt.Sprintf("%x", sha256.Sum256(data)), Bytes: int64(len(data))}
	s.outputs[id] = handle
	return &handle, nil
}

func (s *Session) readOutput(ctx context.Context, call core.ToolCall) (core.ToolResult, error) {
	var args struct {
		ID     string
		Offset int
	}
	if err := json.Unmarshal(call.Args, &args); err != nil {
		return core.ToolResult{}, err
	}
	handle, ok := s.outputs[args.ID]
	if !ok || args.Offset < 0 || int64(args.Offset) >= handle.Bytes {
		return core.ToolResult{Outcome: core.ToolOutcomeDenied, Output: "Unknown artifact or offset outside output."}, nil
	}
	req := agent.DispatchRequest{Call: call, Version: "1", RetryRead: true, Declared: core.EffectDeclaration{
		Reads: []core.PathEffect{{Path: handle.URI}}, Observation: core.ObservationObserved}}
	return agent.Dispatch(ctx, s.journal, req, func(ctx context.Context, _ agent.DispatchRequest) error { return ctx.Err() },
		func(ctx context.Context, _ core.Invocation, observe func(core.ObservedEffect) error) (core.ToolResult, error) {
			data, err := os.ReadFile(filepath.Join(s.dir, handle.ID))
			if err := observe(core.ObservedEffect{Class: core.EffectClassRead, Target: handle.URI, Observation: core.ObservationObserved}); err != nil {
				return core.ToolResult{}, err
			}
			if ctx.Err() != nil {
				return core.ToolResult{Outcome: core.ToolOutcomeCancelled}, nil
			}
			if err != nil {
				return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Saved output unavailable."}, nil
			}
			if fmt.Sprintf("%x", sha256.Sum256(data)) != handle.SHA256 {
				return core.ToolResult{Outcome: core.ToolOutcomeFailed, Output: "Saved output changed."}, nil
			}
			end := min(args.Offset+4096, len(data))
			return core.ToolResult{Outcome: core.ToolOutcomeOK, Output: strings.ToValidUTF8(string(data[args.Offset:end]), "�"), Artifact: &handle}, nil
		})
}
