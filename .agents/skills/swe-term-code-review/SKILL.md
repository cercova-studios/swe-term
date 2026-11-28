---
name: swe-term-code-review
description: Reviews a swe-term change, bookmark, pull request or named files for correctness, safety, error handling, architecture fit, tests, performance and readability, and reports prioritized, evidence-backed findings with fixes. Use when asked to review or improve code in this repository, and before presenting a non-trivial change as done.
---
<scope>
1. Review the change, not the whole repository, unless the request names other
   files. Get the patch from Jujutsu, the source of revision truth here:
   `jj diff --git -r <rev>` (default `@`), or `gh pr diff <n>` for a pull
   request. When the request names files, review only those files.
2. Read root `ARCHITECTURE.md` Sections 5, 9 and 10 for the touched area, and
   Section 14 if the change touches an item it lists.
3. Read the changed code and its callers before you judge it. A finding taken
   from the diff alone often misses the guard one call up.
4. Do not edit files. Put the fix in the finding; the requester applies it.
</scope>

<checklist>
Work through these in order. Earlier items outrank later ones.

1. **Correctness.** Logic, edge cases (nil, empty, zero, negative, boundary),
   state transitions, ordering and concurrency.
2. **Safety and security.** Input validation at trust boundaries, injection,
   secrets in source or logs (see the Doppler rules in `AGENTS.md`), approval
   and permission boundaries.
3. **Error handling.** Failures stay visible. Flag swallowed errors, silent
   fallbacks, and success reported without evidence. Paths that `AGENTS.md`
   calls fail-closed must fail closed.
4. **Architecture.** Invariant violations (Section 10), layer or port
   crossings, `ARCHITECTURE.md` drift left unfixed, and stale compatibility
   surfaces left after a rename or removal.
5. **Tests.** Apply the `<testing>` policy in `AGENTS.md` in both directions:
   flag risky logic with no fail-closed or journey test, and flag helper,
   snapshot or echo tests that should not land. A regression test must fail
   without the fix.
6. **Performance.** Complexity, repeated I/O, unbounded memory and leaked
   resources, on paths where they matter.
7. **Readability.** Names, function size, misleading comments, duplication.

For over-engineering, run the `ponytail-review` skill if it is available and
report its findings under item 7 instead of repeating its checklist here.
</checklist>

<evidence>
- Tie each finding to `path:line` and a concrete failure: this input or state
  produces this wrong result.
- Verify cheaply when you can: run the affected tests (`just test`,
  `cargo test` in the extension) or a scratch reproduction outside the
  repository. Label a finding you could not verify as `plausible`.
- Do not invent issues to fill the report. If the code is sound, say so.
</evidence>

<output>
Severity:
- **Critical**: wrong behavior, data loss or a security hole. Fix before merge.
- **Major**: will cause a bug or real maintenance cost.
- **Minor**: polish. Report at most five.

For each finding, most severe first:

```markdown
### <short title>
**Severity**: Critical | Major | Minor · **Location**: `path:line` · **Area**: <checklist item>

**Problem**: what is wrong and the failure it causes.
**Fix**: the change, with code when it helps, and any tradeoff.
```

Group findings that share one cause. End with a summary:

1. Counts by severity.
2. The top three fixes.
3. A verdict: approve, or request changes.
4. The checks you ran with their results, and what remains unverified.
</output>
