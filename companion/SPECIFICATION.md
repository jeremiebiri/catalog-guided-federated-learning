# Reviewer inventory and executable specification

The manuscript's Supplementary File S1 is
`Catalog_Guided_FL_Reviewer_Supplement.zip`. It is self-contained for offline
inspection after Python dependencies have been installed. No journal submission
or public deposit is implied by this prepared package.

## Reference interfaces and executed profiles

| Record | File under `schemas/` | Executed coverage |
| --- | --- | --- |
| Discovery view | `discovery-record.schema.json` | General proposed interface; the catalog experiment uses its explicitly documented five-field synthetic projection, not every draft property |
| Four-dimensional local decision | `eligibility-decision.schema.json` | Profiles 0.1/0.2 validate structure and selected live/binding conditions |
| Frozen study | `study-manifest.schema.json` | Profiles 0.1/0.2 validate structure and common approvals |
| Detached approval | `approval.schema.json` | General interface; executable approval bodies use the narrower body/JWS wire profile in `protocol.py` |
| Round descriptor | `round-descriptor.schema.json` | Profiles 0.1/0.2 validate structure, signature, head and attempt bindings |
| General round commit | `round-commit.schema.json` | Wider proposed interface, not a complete production state machine |
| Integrated synthetic commit | `integrated-commit.schema.json` | Exact profile 0.2 saved envelope; structure plus separate cryptographic/artifact audit |

The integrated schema embeds the descriptor structure so no web resolution is
needed. Each `body` is canonicalized with RFC 8785, hashed with SHA-256, and
authenticated by detached EdDSA JWS. The envelope `jws` field has an empty
payload component; the canonical `body` supplies that payload. Study approvals
sign the common manifest digest. Site contributions sign the task-approved
snapshot, actual input/output tensor hashes, descriptor, sample count, execution
key, and authorization epoch. Site acknowledgments and the coordinator sign
the proposal digest. Public keys are in each job's `context.json`; private keys
are not saved. Signatures authenticate claims under a supplied trusted context;
they do not certify an honest host, clinical extraction, or key issuer.

Profile 0.1 uses synthetic snapshot/model digest tokens and a separate learning
emulator. Profile 0.2 hashes actual generated snapshot buffers and actual
seven-coefficient tensor files, performs local training, and commits its output.
Neither is a secure-aggregation or differential-privacy implementation.

## Reproduce and audit

Use Python 3.12 and `prototype/requirements.txt` (the recorded run used 3.12.14).
From `prototype/`, after creating a virtual environment:

```bash
python -m pip install -r requirements.txt
python run_experiments.py --output reproduced_components
python run_catalog_evaluation.py --output reproduced_catalog
python run_catalog_evaluation.py --audit catalog_results/jobs/seed11_q0_semantic
```

Use a **new output directory** for each full run; an existing initialized ledger
is deliberately not silently overwritten. `--audit` reads existing artifacts
and performs no training. It verifies signed approvals, exact snapshot bytes,
descriptor/contribution links, contiguous parents, reconstructed tensor means,
and the final registry head. It also validates the saved commit-envelope schema.
This is a consistency audit under the supplied public-key context, not proof of
independent institutional governance or retrospective wall-clock status truth.

`catalog_results/config.json` fixes seeds, cohorts, quality settings and optimizer.
`catalog_job_metrics.csv` retains every one of the 45 jobs. `catalog_summary.json`
and `report.json` derive aggregates; a roster with fewer than three sites fails
explicitly and has undefined predictive metrics. Do not discard that failure
when comparing Brier scores. Per-job eligibility logs, public contexts, real
model files and SQLite records enable inspection. `enforcement/cases.json` and
`enforcement/race_orders.json` retain all 17 controls and 20 race orders.

## Transaction and recovery boundary

One trusted SQLite authority orders registered study revocation, execution
claims, contribution completion, and model-head updates with `BEGIN IMMEDIATE`.
Revocation increments an epoch; completion/commit at an old or revoked epoch
fails. Concurrent proposals use expected-parent compare-and-swap. An unfinished
job reservation blocks another training invocation; no automatic crashed-job
reclaim, distributed consensus, external-side-effect transaction, or human
approval process is implemented. Fixed synthetic clock/status responses test
rules, not clock synchronization. The institutional host, metadata truth and
permissions remain trusted fixtures.

Curated aliases and controlled corruption test selection behavior. They do not
validate medical terminology mapping, the published text classifier, or a
clinical dataset. Local test labels are pooled only because all data are
synthetic; a real deployment needs an authorized evaluation/release mechanism.
