//go:build darwin || linux

package agent

import (
	"os"
	"syscall"
)

// The kernel releases ownership on close or process death.
func init() {
	lockOwner = func(file *os.File) error {
		return syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	}
}
