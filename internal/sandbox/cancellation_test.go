//go:build darwin || linux

package sandbox

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"github.com/cercova-studios/swe-term/agent"
	"github.com/cercova-studios/swe-term/core"
)

// A pipe holds the read open until after cancellation. A successful file
// read must not turn the cancelled action into a successful page.
func TestCancelInFlightPage(t *testing.T) {
	dir := t.TempDir()
	j, err := agent.OpenToolJournal(filepath.Join(dir, "log"))
	if err != nil {
		t.Fatal(err)
	}
	defer j.Close()
	file := filepath.Join(dir, "page")
	if err := syscall.Mkfifo(file, 0600); err != nil {
		t.Fatal(err)
	}
	handle := core.ArtifactHandle{ID: "page", URI: "artifact:page", SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte("x"))), Bytes: 1}
	s := Session{journal: j, dir: dir, outputs: map[string]core.ArtifactHandle{"page": handle}}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	call := core.ToolCall{ID: "read", Name: ReadOutput.Name, Args: json.RawMessage(`{"id":"page","offset":0}`)}
	done := make(chan error, 1)
	go func() {
		got, err := s.Dispatch(ctx, call)
		if err == nil && got.Outcome != core.ToolOutcomeCancelled {
			err = fmt.Errorf("unexpected page: %+v", got)
		}
		done <- err
	}()
	deadline := time.Now().Add(5 * time.Second)
	for {
		writer, err := os.OpenFile(file, os.O_WRONLY|syscall.O_NONBLOCK, 0)
		if err == nil {
			cancel()
			if _, err := writer.WriteString("x"); err != nil {
				writer.Close()
				t.Fatal(err)
			}
			if err := writer.Close(); err != nil {
				t.Fatal(err)
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatal(err)
		}
		time.Sleep(time.Millisecond)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}
