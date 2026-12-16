# MIC3_AUTOFOCUS working agreement

1. **Use the original scientific implementation.** For an existing metric or published method, locate the authors’ code, record its repository, revision and callable, and invoke it with its documented preprocessing and parameters. Keep upstream source intact. If an implementation cannot be verified or run, flag the gap before proposing a substitute. Label any project-specific feature or adaptation explicitly.
2. **Claude implements.** Reuse existing project adapters where they pass direct comparison with upstream. Keep integration, data handling and experiment code separate from upstream algorithms.
3. **Codex reviews.** Check source fidelity, code correctness, optical interpretation, leakage, runtime and reproducibility. Add targeted tests and debug discrepancies where needed. Report which checks ran and which claims the results support.
