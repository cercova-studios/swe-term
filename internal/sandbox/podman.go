package sandbox

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"
)

const image = "docker.io/library/python:3.12-slim"

const podmanProcess = "podman"

// Podman uses a locally provisioned image and a private tmpfs.
type Podman struct{}

func (Podman) Profile() Profile {
	return Profile{Process: podmanProcess, Offline: true, PrivateWorkspace: true,
		NoHostCredentials: true, NonRoot: true, ReadOnlyRoot: true, ResourceLimits: true, KillOnReset: true}
}

type podmanRuntime struct {
	dir, name string
	running   bool
}

func (Podman) Open(ctx context.Context, dir string) (Runtime, error) {
	s := &podmanRuntime{dir: dir, name: "swe-term-" + rand.Text()}
	if err := s.command(ctx, "image", "exists", image).Run(); err != nil {
		return nil, fmt.Errorf("agent requires running Podman and %s locally (on macOS try podman machine start): %w", image, err)
	}
	return s, nil
}

// Podman receives only local configuration paths. Never forward provider keys,
// proxy settings, remote endpoint overrides or the caller's working directory.
func (s *podmanRuntime) command(ctx context.Context, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, podmanProcess, args...)
	cmd.Dir = s.dir
	cmd.Env = []string{}
	for _, k := range []string{"HOME", "PATH", "TMPDIR", "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME"} {
		if v, ok := os.LookupEnv(k); ok {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	cmd.WaitDelay = 2 * time.Second
	return cmd
}

func (s *podmanRuntime) start(ctx context.Context) error {
	if s.running {
		// The container can exit between commands, including on its own timeout.
		names, err := s.command(ctx, "ps", "--filter", "name=^"+s.name+"$", "--format", "{{.Names}}").Output()
		if err != nil {
			return fmt.Errorf("check sandbox state: %w", err)
		}
		if strings.TrimSpace(string(names)) == s.name {
			return nil
		}
		if err := s.Reset(); err != nil {
			return err
		}
	}
	cmd := s.command(ctx, "run", "--name", s.name, "--detach", "--rm", "--pull=never",
		"--network=none", "--http-proxy=false", "--no-hosts", "--read-only",
		"--cap-drop=all", "--security-opt=no-new-privileges", "--user=65534:65534",
		"--pids-limit=64", "--memory=256m", "--cpus=1", "--timeout=3600",
		"--tmpfs=/work:rw,size=64m,mode=1777", "--workdir=/work", image, "sleep", "3600")
	s.running = true
	if err := cmd.Run(); err != nil {
		return errors.Join(fmt.Errorf("start offline sandbox: check Podman and local image %s: %w", image, err), s.Reset())
	}
	return nil
}

func (s *podmanRuntime) Reset() error {
	if !s.running {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := s.command(ctx, "rm", "--force", "--time=0", "--ignore", s.name).Run(); err != nil {
		return fmt.Errorf("remove sandbox %s: %w", s.name, err)
	}
	s.running = false
	return nil
}

func (s *podmanRuntime) Start(ctx context.Context, command string) (Command, error) {
	if err := s.start(ctx); err != nil {
		return Command{}, err
	}
	cmd := s.command(ctx, "exec", s.name, "/bin/sh", "-c", command)
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return Command{}, errors.New("Cannot open sandbox output.")
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return Command{}, errors.New("Cannot start sandbox command.")
	}
	return Command{Process: cmd.Args[0], Output: pipe, Wait: cmd.Wait}, nil
}
