# Prospective eICU workload and analysis notes

- Dataset eICU v2.0 is credentialed and has **not** been accessed for this manuscript.
- 24-hour landmark: adult ICU admissions, first ICU encounter per hospitalization, alive and present at the landmark. Predict death before index-hospital discharge conditional on landmark survival.
- Primary site-panel engineering thresholds proposed: 200 qualifying encounters, 25 deaths, 25 non-events, coverage of five vital interfaces; rank by qualifying encounter count then anonymized group ID; nested 5/10/20 panels. Confirm thresholds before data access.
- Shared feature coordinates across sites; avoid site-local z-scoring for FedAvg of logistic-regression coefficients. The paper names proposed reference centers/scales explicitly.
- Primary software-equivalence conditions: float64, lossless serialization, deterministic contributor ordering, matching seeds and exact splits. This does not imply clinical equivalence.
- RQ2a: 30 **valid** paired workloads, 600-second cap, setup charged per arm and amortized over N=30 before capping. Failed valid jobs score 600; negative fixtures belong to conformance tests.
- 10,000 workload-pair bootstrap resamples, 2.5/97.5 percentile limits, no independent-site uncertainty claim. Patient prediction uncertainty uses clusters across a fixed site panel and leaves sites fixed; cross-site patients assigned to a deterministic primary stratum for sampling.
- No outcomes, latency, privacy guarantees, or successful security tests are included.
