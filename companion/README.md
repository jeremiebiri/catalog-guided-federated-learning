# Manuscript specification and synthetic reviewer supplement

Start with [SPECIFICATION.md](SPECIFICATION.md). This package contains the proposed
reference interfaces, two executed synthetic profiles, and archived raw evidence.
No patient data or clinical results are included. The same directory is shipped
inside the LaTeX project and as the standalone reviewer supplement.

- `schemas/`: six reference JSON Schema 2020-12 interfaces plus the integrated
  profile 0.2 commit-envelope schema. Portable URNs identify schema versions;
  they are identifiers, not claims of a hosted public archive.
- `examples/`: fictional, unsigned architecture examples. The A+D protected-
  additive example is deliberately blocked (two sites; at least three required).
  Repeating hex values are illustrative tokens, not executed artifact hashes.
- `prototype/results/`: executed profile 0.1 component cases, learning emulator,
  scaling traces, configuration and recorded numerical environment.
- `prototype/catalog_results/`: executed profile 0.2 catalog selection, actual
  generated snapshots, trained tensors, signed records, SQLite registries, and
  enforcement/race outcomes. Only public verification keys are archived.
- `conformance/`: the broader proposed fixture plan; not every planned case is
  implemented by the restricted prototypes.
- `protocols/`: the wider proposed deployment/privacy and future clinical design.
  These plans are distinct from the narrower executed evidence.

The package is prepared for reviewer attachment; no journal upload or public
deposit has been performed. A permanent public identifier has not been assigned.
