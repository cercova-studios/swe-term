package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
)

func TestAgentToolExchange(t *testing.T) {
	for _, batch := range []bool{false, true} {
		t.Run(fmt.Sprintf("batch=%t", batch), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Previous string `json:"previous_response_id"`
					Input    []struct {
						Role, Type, Output string
						CallID             string `json:"call_id"`
					}
					Tools    []struct{ Name string }
					Parallel *bool `json:"parallel_tool_calls"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					return
				}
				if len(request.Tools) != 1 || request.Tools[0].Name != "inspect" || request.Parallel == nil || *request.Parallel {
					t.Error("wrong tool catalog")
				}
				w.Header().Set("Content-Type", "text/event-stream")
				output := ""
				if request.Previous == "" {
					if len(request.Input) != 2 || request.Input[0].Role != "assistant" || request.Input[1].Role != "user" {
						t.Error("lost message roles")
					}
					output = `{"type":"function_call","name":"inspect","call_id":"call_a","arguments":"{}","status":"completed"}`
					if batch {
						output += "," + output
					}
				} else {
					if request.Previous != "resp_a" || len(request.Input) != 1 || request.Input[0].CallID != "call_a" || request.Input[0].Type != "function_call_output" || !strings.Contains(request.Input[0].Output, "observed") {
						t.Error("lost tool result")
					}
					fmt.Fprint(w, "data: "+`{"type":"response.output_text.delta","delta":"done"}`+"\n\n")
				}
				fmt.Fprintf(w, "data: "+`{"type":"response.completed","response":{"id":"resp_a","model":"gpt-6.3-astra","output":[%s],"usage":{"input_tokens":100,"output_tokens":5,"total_tokens":105}}}`+"\n\n", output)
			}))
			defer server.Close()
			t.Setenv("OPENAI_BASE_URL", server.URL+"/v1")
			calls := 0
			agent := agent.Agent{Provider: New("fixture", "gpt-6.3-astra"), MaxTurns: 2, Tools: []core.ToolDefinition{{Name: "inspect", Schema: json.RawMessage(`{"type":"object"}`)}}, Dispatch: func(context.Context, core.ToolCall) (core.ToolResult, error) {
				calls++
				return core.ToolResult{Outcome: core.ToolOutcomeOK, Output: "observed"}, nil
			}}
			ch, err := agent.Stream(t.Context(), core.StreamRequest{Messages: []core.Message{{Role: core.RoleAssistant, Content: "ready"}, {Role: core.RoleUser, Content: "check"}}})
			if err != nil {
				t.Fatal(err)
			}
			var totals core.UsageTotals
			response, err := core.ObserveResponse(ch, func(e core.StreamEvent) {
				if e.Kind == core.EventStep {
					totals.Add(e.Usage)
				}
			})
			if batch {
				if err == nil || !strings.Contains(err.Error(), "single complete tool call") || calls != 0 {
					t.Fatalf("batch: %d calls, %v", calls, err)
				}
				return
			}
			totals.Add(response.Usage)
			if err != nil || calls != 1 || response.Text != "done" || totals.TotalTokens != 210 || !totals.CostKnown || totals.CostUSD != 0.002 {
				t.Fatalf("calls=%d response=%+v totals=%+v err=%v", calls, response, totals, err)
			}
		})
	}
}
