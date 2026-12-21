package sandbox

import (
	"context"
	"io"
)

// Backend is selected by the host. Its isolation guarantees are a contract
// for trusted implementations, checked against a real runtime in tests.
type Backend interface {
	Profile() Profile
	// Open checks availability without running user commands. Each call owns
	// a fresh runtime. The private working directory must never enter the guest.
	Open(ctx context.Context, dir string) (Runtime, error)
}

type Profile struct {
	Process                                            string
	Offline, PrivateWorkspace, NoHostCredentials       bool
	NonRoot, ReadOnlyRoot, ResourceLimits, KillOnReset bool
}

func (p Profile) permitsShell() bool {
	return p.Offline && p.PrivateWorkspace && p.NoHostCredentials &&
		p.NonRoot && p.ReadOnlyRoot && p.ResourceLimits && p.KillOnReset
}

// Runtime runs sh with Python 3 in /work. Start must honor cancellation,
// unblock output reads on cancellation and recover from a lost workspace.
type Runtime interface {
	Start(ctx context.Context, command string) (Command, error)
	// Reset destroys all guest processes and files. It is idempotent and
	// must work even when the command context has already expired.
	Reset() error
}

// Command reports the observed host process after launch. Drain the combined
// output or cancel the context before calling Wait exactly once.
type Command struct {
	Process string
	Output  io.Reader
	Wait    func() error
}
