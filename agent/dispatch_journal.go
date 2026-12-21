package agent

import (
	"errors"
	"fmt"
	"os"
	"sync"

	"github.com/cercova-studios/swe-term/core"
)

// Platforms without a kernel-backed owner lock must refuse the journal.
var lockOwner = func(*os.File) error {
	return errors.New("agent journal locking requires macOS or Linux")
}

// ToolJournal holds the exclusive owner lock for a private, host-managed
// session directory. The host assigns one such directory per workspace.
type ToolJournal struct {
	journal *core.FileControlJournal
	owner   *os.File
	mu      sync.Mutex
}

func OpenToolJournal(path string) (*ToolJournal, error) {
	owner, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, fmt.Errorf("lock tool journal: %w", err)
	}
	if err := lockOwner(owner); err != nil {
		return nil, errors.Join(fmt.Errorf("lock tool journal: %w", err), owner.Close())
	}
	journal, err := core.NewFileControlJournal(path)
	if err != nil {
		return nil, errors.Join(err, owner.Close())
	}
	return &ToolJournal{journal: journal, owner: owner}, nil
}

func (j *ToolJournal) Close() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.journal == nil {
		return nil
	}
	err := j.journal.Close()
	j.journal = nil
	return errors.Join(err, j.owner.Close())
}

func (j *ToolJournal) verifyCheckpoint(call core.ToolCall) error {
	if j == nil {
		return errors.New("pending tool call requires a trusted recovery checkpoint")
	}
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.journal == nil {
		return errors.New("tool journal is closed")
	}
	_, prior, _, err := loadDispatch(j.journal, call)
	if err != nil {
		return err
	}
	if prior.ID == "" {
		return errors.New("no journaled intent for recovered call")
	}
	return nil
}
