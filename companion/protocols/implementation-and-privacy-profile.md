# Prospective implementation obligations

1. Canonicalize all JSON bodies using RFC 8785 JCS, then calculate SHA-256 over exact canonical bytes. The cryptographic signer uses an approved detached JWS suite and verified institutional keys.
2. Local policy services check all four eligibility dimensions, catalog versions, active dataset snapshot commitments, permitted use, current validity, and signed/active decisions. Adopt a conservative skew margin before both issue and expiry transitions.
3. Secure additive aggregation of weighted numerators and counts **does not** provide secure division when the denominator remains secret. A plaintext total count can expose individual counts by subtracting observations over changing rosters. Reject the combination unless privacy analysis approves the release.
4. Two contributing hospitals do not obtain meaningful peer-update confidentiality from an exact released sum if one knows its own update. The sample two-site study intentionally aborts. Thresholds depend on stated collusion and release models; three sites alone is not a proof.
5. Round head advances after the signed proposed commit has been acknowledged by all required survivors and current status remains valid. A failed attempt is logged but never advances the committed-model head.
6. Poisoning defense modes include postaggregate held-out validation, input commitment proofs, or protected robust aggregation, subject to compatible security definitions. None has been implemented in this bundle.
7. Retain a durable privacy ledger across catalog disclosures and model-training outputs if claiming a differential-privacy budget. Record-level and patient-level accounting are not interchangeable without a bounded contribution model.
