# Executed synthetic prototypes

These are restricted research demonstrations, not a clinical system. Profile
0.1 tests protocol components and a separate learning emulator; profile 0.2
connects catalog selection, signed authorization, actual generated snapshot
bytes, local learning, and committed model tensors. No patient data are used.

## Reproduce

Python 3.12.14 and the pinned packages in `requirements.txt` were used. In a
virtual environment, from this directory:

```bash
python -m pip install -r requirements.txt
python run_experiments.py --output reproduced_components
python run_catalog_evaluation.py --output reproduced_catalog
python run_catalog_evaluation.py --audit catalog_results/jobs/seed11_q0_semantic
```

Choose a new output directory for each full run. Existing initialized ledgers
are intentionally not overwritten. The final command audits the archived job
without training. Fresh signatures/nonces and SQL thread ordering vary; fixed
learning metrics should reproduce in the recorded numerical environment, and
the same enforcement invariants should hold. Timings vary with host load.

## Implemented scope

`protocol.py` implements RFC 8785/SHA-256, detached EdDSA JWS with ephemeral
Ed25519 keys, eligibility/study/descriptor schema checks, common-study approvals,
signed challenge-bound status responses, attempt/nonce binding, and a SQLite
execution/model-head ledger. Keys have no external institutional certification.
The status service uses a fixed synthetic clock, ten-second response lifetime,
and two-second skew setting; these are acceptance-rule fixtures.

`run_experiments.py` executes all 81 eligibility tuples, 33 selected negative
faults and seven execution/recovery controls. It records serial admission
scaling at 5/10/20/50 simulated sites and a separate ten-site logistic emulator
comparing parallel FedAvg and forward/reverse sequential circulation under
equal gradient-step budgets. Identical-input reruns are only a repeatability
check, not two independently implemented coordinators.

`catalog_pipeline.py` and `run_catalog_evaluation.py` implement profile 0.2:

- Five seeds, 40 synthetic sites each, 20 scientifically compatible sites and an
  independently fixed set of 16 fully eligible sites. Each snapshot contains
  actual generated arrays and trusted local semantics/permission fixtures.
- Registry-all, exact-keyword and curated semantic discovery under 0/15/30%
  independent per-field corruption. Missing metadata goes to local review;
  known conflicts are excluded. All rules share the local gate and optimizer.
- SHA-256 of the same snapshot buffer parsed for training, rechecks before local
  update release and model commitment, actual seven-coefficient tensors, signed
  contribution receipts, site acknowledgments and a coordinator signature.
- SQLite execution claims, completed receipts, study-status epoch and expected-
  parent compare-and-swap. Separate connections test concurrent duplicate job
  claims, competing same-parent commits and revocation/commit ordering.
- Offline schema/signature/artifact audit of all 440 archived commits. The
  auditor reconstructs each weighted aggregate from real saved tensors.

## Metrics and interpretation

The catalog suite has 45 jobs; one keyword roster at 30% corruption has only two
eligible sites and fails explicitly. Predictive metrics are conditional on the
44 completed jobs. Every test uses the same held-out 1,280-record reference panel
per seed, including sites excluded from training. The independent eligibility
denominator is 16, rather than the matcher output. All admissions, exclusions,
precision/recall, metadata accuracy/completeness and completion counts are kept.
Curated aliases are deliberately simple; performance is not compared with a
deployed medical semantic system or TrainTracks/PADME.

`control_ms` in the catalog CSV measures elapsed ten-round workflow time minus
the timed local gradient computations. It includes tensor I/O, signing,
verification, ledger operations, proposal construction and aggregation.
`governance_ms` adds discovery, local checks and study/key/approval setup. It is
a software work/latency diagnostic, not human governance time. Construction or
refresh of the catalog, offline audit, scoring, human work and network transport
are outside that sum. There is no matched amortized RQ2a timing experiment.

Profile 0.1's admission timing is a separate post-warmup component benchmark.
Manifest fan-out is a calculated serialized-payload count, not WAN packet
traffic. Reported intervals describe repetition/generator variation, not
independent healthcare institutions.

## Limits

One trusted host/database replaces independently administered institutions.
Metadata truth, local policies and the public-key context are trusted fixtures.
The study epoch atomically orders registered revocation with commit; it is not
an atomic decision across an independent status service or external process.
An unfinished reservation blocks duplicate training, with no automatic crash
reclamation. A completed-key retry exposes its recorded completion; this is not
exactly-once completion of arbitrary training side effects.

There is no WAN, institutional container, certified key rotation, witnessed
registry, privacy-preserving evaluation, secure aggregation, confidential
division, differential-privacy accountant or poisoning defense. Profiles use
the restricted-aggregate mode and reject requests for the unimplemented
protected-additive mode. Sample counts and contribution tensors are visible in
this synthetic trusted-host demonstration. Snapshot hashes authenticate bytes,
not truthful clinical content or a non-compromised host. The gate is not a
learned malicious-update detector. No clinical benefit, platform superiority,
regulatory compliance or full deployment security is established.

## Evidence inventory

- `results/`: profile 0.1 configuration/environment, case-level controls,
  admission repetitions, learning traces, site metrics and Figure 3 data.
- `catalog_results/config.json`, `environment.json`: profile 0.2 fixed settings,
  dependencies, host and clock/thread notes.
- `catalog_job_metrics.csv`, `catalog_summary.json`, `report.json`: all jobs and
  derived summaries, including failures; Figure 4 is generated from these data.
- `generated/`: 200 actual synthetic snapshots and the 15 versioned catalogs.
- `jobs/`: local eligibility logs, public contexts, actual tensor files and
  signed committed records in per-job SQLite databases. No private keys saved.
- `enforcement/cases.json`, `race_orders.json`: 17 controls and 20 race orders;
  enforcement fixture folders retain their actual artifacts for inspection.

The broad draft conformance plan and unsigned cardiovascular example remain
distinct from executed evidence. See `../SPECIFICATION.md` for exact wire
profiles. This supplement is prepared for attachment; it has not been deposited
at a permanent public archive or submitted to the journal.
