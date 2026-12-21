# swe-term

swe-term (`st`) streams model responses in a terminal UI or a one-shot command.
It supports OpenAI and a local mock provider, layered configuration, and optional
OpenTelemetry tracing.

```sh
just run --provider mock                 # TUI without a network call
just run --provider mock "Hello"         # one-shot response
just run "Explain this error message"    # OpenAI; requires OPENAI_API_KEY
just run --reasoning high "Explain this algorithm"
```

Use `/config`, `/help`, and `/quit` in the TUI. Ordinary chat sends one request per turn.
The [architecture contract](ARCHITECTURE.md) describes interfaces and operating
invariants. [Distiller](extensions/distiller/README.md) separately extracts articles
and converts HTML or born-digital PDFs into ebooks.

## Run an Astra agent

Agent mode uses Podman, the first sandbox backend. If Podman is unavailable,
agent mode stops. Ordinary chat needs no sandbox.

Set `OPENAI_API_KEY` and start local Podman (on macOS, `podman machine start`
for an existing VM). Provision the image once with `podman pull docker.io/library/python:3.12-slim`.

```sh
go build -o st .
./st --agent
./st --agent --trace "astra-$(date +%s).jsonl"
./st --agent --turns 3 "Use Python to verify that the first 10 odd numbers sum to 100."
```

`--agent` selects `gpt-6.3-astra` with high reasoning and authorizes automatic
commands in an offline Linux container with Python 3 and an empty `/work`.
The shell has no checkout mount. Prompts and tool results go to OpenAI.
Use synthetic inputs and keep secrets out of commands. One-shot mode writes
requested actions, outcomes and usage to stderr and the final answer to stdout.

Choose effort with `--reasoning` (low, medium, high, xhigh or max). Each prompt
allows eight model calls by default (`--turns` requires `--agent` and accepts 1–64). Each call allows
4,096 output tokens. The last call must answer. API spend depends on usage.

Files persist between prompts. Esc interrupts a turn. Cancelling a running
command, exceeding 30 seconds or exceeding 1 MiB of output resets the sandbox
and loses its files. The model can page through output past the first 4 KiB
with `read_output`. The container expires after one hour. If it exits,
the next command starts with an empty workspace. Exit removes
the container, temporary journal and saved outputs.

Use `--trace PATH` to keep a private JSONL file after exit. Choose a new path
for each session. Follow it with `tail -f PATH` in another terminal. Each prompt
starts at zero milliseconds. Subtract adjacent `elapsed_ms` values within that
prompt to time a step. A `requested` event records the model's choice. Only
`result` reports a tool outcome. A turn limit can prevent execution.

The trace includes token counts and estimated USD cost for reported model
steps (`null` means unknown). It excludes prompts, arguments, output and error
text. A prompt without a terminal event is incomplete. Use the trace for
diagnostics only. It cannot restore files or resume the session.

## Setup

Install Go at the version in [go.mod](go.mod) and `just`. Contributor tooling also
uses Jujutsu (`jj`) and `gh`; see [CONTRIBUTING.md](CONTRIBUTING.md). Optional
`nix develop` provides Go, just, jj, gh, rustc, and cargo.

## Configuration

Precedence: defaults < user config < project config < flags.

- User config: `$SWE_TERM_HOME/config.toml`; by default `$XDG_CONFIG_HOME/swe-term`,
  otherwise `~/.config/swe-term`. Keys: `provider`, `model`, `reasoning`, `env_key`.
- Project config: `.swe-term/config.toml`, found from the working directory.
  Keys: `provider`, `model`, `reasoning`. Project config cannot set `env_key` or
  `base_url`.
- Flags: `--provider`, `--model`, `--reasoning`
  (`none|minimal|low|medium|high|xhigh|max`), and `--config <path>`.
- Providers: `openai` is the default and reads `OPENAI_API_KEY`; `mock` needs no key.
- Tracing: set `OTEL_EXPORTER_OTLP_ENDPOINT` or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`.
  With both unset, tracing opens no connection.

Keep key values out of config files. `env_key` names the environment variable
that holds the key.

## Development

```sh
just setup       # initialize contributor tooling and hooks
just doctor      # check required tools
just test
just vet
just fmt
just drift       # compare against the versioned architecture baseline
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): layers, domain contracts, invariants and
  extension points, marked `Implemented` or `Target`.
- [CONTRIBUTING.md](CONTRIBUTING.md): setup, checks, Jujutsu and PR delivery,
  work items and research records.
- [Mechanism ledger](docs/core/MECHANISM_LEDGER.md): mechanism classification,
  shipping conditions and evidence requirements.
- [experiments/README.md](experiments/README.md): specification,
  preregistration, isolation and evidence promotion.
- [Distiller](extensions/distiller/README.md): article extraction and ebook conversion.

Specs, plans and task lists are artifacts on
[GitHub issues](https://github.com/cercova-studios/swe-term/issues). Rationale,
research, framework comparisons and the research summary are in the
[project wiki](https://github.com/cercova-studios/swe-term/wiki).

## License

No license file is present. Treat this repository as all-rights-reserved.
