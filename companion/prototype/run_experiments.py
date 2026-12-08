"""Run the fixed synthetic protocol, scaling, and learning experiments.

Usage: python run_experiments.py --output results
All data are generated; no clinical dataset is downloaded. No secure aggregation,
DP mechanism, deployed FL platform, network traffic, or hospital is emulated.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.metadata
import itertools
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

# Constrain linear-algebra scheduling before importing numpy.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from sklearn.metrics import roc_auc_score

from protocol import (DIMENSIONS, NOW, Profile, Registry, Reject, canonical,
                      digest, strict_loads, timestamp)

CONFIG = {"profile": "synthetic-prototype-0.1", "admission_combinations": 81,
          "scaling_sites": [5, 10, 20, 50], "scaling_repetitions": 30,
          "data_seeds": [11, 23, 37, 53, 71], "sites": 10,
          "train_per_site": 160, "validation_per_site": 80, "test_per_site": 80,
          "features": 6, "rounds_or_cycles": 50, "local_epochs": 2,
          "eta": 0.05, "l2": 0.001, "validation_brier_target": 0.20,
          "regimes": ["IID", "heterogeneous"],
          "methods": ["FedAvg", "Sequential-forward", "Sequential-reverse"]}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def conformance(out):
    results = []
    p = Profile(["A", "B", "C", "D"])
    # The sole eligible reference tuple is fixed independently of the matcher.
    reference_allowed = {("pass", "pass", "pass", "pass")}
    for statuses in itertools.product(["pass", "fail", "review"], repeat=4):
        env = p.decision("A", statuses)
        try:
            p.admit(env, "A")
            accepted, reason = True, "ADMIT"
        except Reject as e:
            accepted, reason = False, str(e)
        results.append({"case": "/".join(statuses), "category": "admission-combination",
                        "reference_accept": statuses in reference_allowed,
                        "observed_accept": accepted, "reason": reason})

    def decision_change(field, value, resign=True):
        def run(q, d):
            e = copy.deepcopy(q.decisions["A"])
            e["body"][field] = value
            if resign:
                e = q.keys.sign(e["body"], "A")
            q.admit(e, "A")
        return run

    def dimension_change(kind):
        def run(q, d):
            b = copy.deepcopy(q.decisions["A"]["body"])
            if kind == "missing":
                del b["dimensions"]["governance"]
            elif kind == "extra":
                b["dimensions"]["extra"] = {"status": "pass", "evidence_ref": "local:x"}
            else:
                b["dimensions"]["governance"]["status"] = "unknown"
            q.admit(q.keys.sign(b, "A"), "A")
        return run

    def descriptor_change(field, value):
        def run(q, d):
            b = copy.deepcopy(d["body"])
            b[field] = value
            q.start(q.keys.sign(b, "coordinator"), "A")
        return run

    def state_fault(kind):
        def run(q, d):
            if kind == "study-revoked":
                q.status.states[q.study_digest] = "revoked"
            elif kind == "decision-revoked":
                q.status.states[digest(q.decisions["A"]["body"])] = "revoked"
            elif kind == "approval-revoked":
                q.status.states[digest(q.approvals["A"]["body"])] = "revoked"
            elif kind == "outage":
                q.status.available = False
            elif kind == "stale":
                q.status.response_age = 30
            elif kind == "status-nonce":
                q.status.forced_nonce = "0" * 32
            elif kind == "policy":
                q.policy["A"] = False
            elif kind == "missing-approval":
                del q.approvals["B"]
            elif kind == "wrong-approval":
                b = copy.deepcopy(q.approvals["B"]["body"])
                b["subject"] = "f" * 64
                q.approvals["B"] = q.keys.sign(b, "B")
            elif kind == "changed-task":
                q.task["local_epochs"] = 3
            q.start(d, "A")
        return run

    def two_site_profile(q, d):
        q.study["privacy_profile"] = "protected-additive"
        # Publish and approve the new synthetic manifest consistently, so that
        # rejection reaches the peer-disclosure/configuration gate.
        q.study_digest = digest(q.study)
        q.approvals = {name: q.keys.sign({"subject": q.study_digest, "role": name,
                                       "issued_at": NOW - 100, "expires_at": NOW + 1000}, name)
                       for name in [*q.sites, "study-authority"]}
        q.registry.create(q.study_digest, q.study["initial_model_digest"])
        q.study["minimum_survivors"] = 2
        # Reset approved digest after the explicit threshold change.
        q.study_digest = digest(q.study)
        q.approvals = {name: q.keys.sign({"subject": q.study_digest, "role": name,
                                       "issued_at": NOW - 100, "expires_at": NOW + 1000}, name)
                       for name in [*q.sites, "study-authority"]}
        q.registry.create(q.study_digest, q.study["initial_model_digest"])
        q.study["collusion_budget"] = 1
        # One contributor knows its own update; with two survivors only one
        # unknown contribution remains. This is an algebraic failure condition.
        q.study_digest = digest(q.study)
        q.approvals = {name: q.keys.sign({"subject": q.study_digest, "role": name,
                                       "issued_at": NOW - 100, "expires_at": NOW + 1000}, name)
                       for name in [*q.sites, "study-authority"]}
        q.registry.create(q.study_digest, q.study["initial_model_digest"])
        q.commit(q.descriptor(), ["A", "B"])

    negatives = {
        "missing-dimension": dimension_change("missing"),
        "extra-dimension": dimension_change("extra"),
        "unknown-status": dimension_change("unknown"),
        "wrong-snapshot": decision_change("snapshot", "f" * 64),
        "wrong-task": decision_change("task_digest", "f" * 64),
        "stale-catalog": decision_change("catalog_version", "obsolete"),
        "wrong-rule-version": decision_change("rules_digest", "f" * 64),
        "altered-signed-body": decision_change("snapshot", "f" * 64, False),
        "expired-decision": decision_change("expires_at", timestamp(NOW - 1)),
        "near-expiry-skew": decision_change("expires_at", timestamp(NOW + 1)),
        "not-yet-valid-skew": decision_change("issued_at", timestamp(NOW)),
        "wrong-parent": descriptor_change("input_model_digest", "f" * 64),
        "wrong-previous-head": descriptor_change("expected_previous_commit_digest", "f" * 64),
        "unapproved-roster": descriptor_change("roster", ["A", "B", "outsider"]),
        "wrong-study": descriptor_change("study_digest", "f" * 64),
        "expired-round": descriptor_change("deadline", timestamp(NOW - 1)),
        "missing-survivor-ack": lambda q, d: q.commit(d, ["A", "B", "C"], acks={}),
        "insufficient-survivors": lambda q, d: q.commit(d, ["A", "B"]),
        "aggregate-validation-fail": lambda q, d: q.commit(d, ["A", "B", "C"], validation_pass=False),
        "two-site-peer-disclosure": two_site_profile,
        "duplicate-json-key": lambda q, d: strict_loads('{"x":1,"x":2}'),
    }
    def reused_nonce(q, d):
        q.start(d, "A")
        b = copy.deepcopy(d["body"])
        b["attempt_number"] = 1
        q.start(q.keys.sign(b, "coordinator"), "A")
    def revoke_before_commit(q, d):
        q.start(d, "A")
        q.status.states[q.study_digest] = "revoked"
        q.commit(d, ["A", "B", "C"])
    negatives["cross-attempt-nonce-reuse"] = reused_nonce
    negatives["revocation-between-start-and-commit"] = revoke_before_commit
    for name in ["study-revoked", "decision-revoked", "approval-revoked", "outage", "stale",
                 "status-nonce", "policy", "missing-approval", "wrong-approval", "changed-task"]:
        negatives[name] = state_fault(name)
    for name, action in negatives.items():
        q = Profile(["A", "B", "C", "D"])
        d = q.descriptor()
        try:
            action(q, d)
            accepted, reason = True, "UNEXPECTED_ACCEPT"
        except Reject as e:
            accepted, reason = False, str(e)
        results.append({"case": name, "category": "fault", "reference_accept": False,
                        "observed_accept": accepted, "reason": reason})
        q.registry.close()

    controls = []
    q = Profile(["A", "B", "C", "D"])
    d = q.descriptor()
    controls.append(("valid-execution", q.start(d, "A") == "EXECUTED"))
    controls.append(("identical-retry-no-retraining", q.start(d, "A") == "RECORDED_STATUS"))
    conflicting = copy.deepcopy(d["body"])
    conflicting["nonce"] = "f" * 32
    try:
        q.start(q.keys.sign(conflicting, "coordinator"), "A")
        conflict_rejected = False
    except Reject:
        conflict_rejected = True
    controls.append(("conflicting-retry-rejected", conflict_rejected))
    cid = q.commit(d, ["A", "B", "C"])
    controls.append(("one-dropout-commit", q.registry.head(q.study_digest)[1] == cid))
    old_head = q.registry.head(q.study_digest)
    try:
        q.commit(q.descriptor(1), ["A", "B"])
    except Reject:
        pass
    controls.append(("insufficient-dropout-preserves-head", q.registry.head(q.study_digest) == old_head))
    try:
        q.commit(d, ["A", "B", "C"])
        replay_rejected = False
    except Reject:
        replay_rejected = True
    controls.append(("committed-round-replay-rejected", replay_rejected))
    with tempfile.TemporaryDirectory() as tmp:
        filename = str(Path(tmp) / "durable.sqlite")
        r = Registry(filename)
        r.execute_once("key", {"request": "same"})
        r.close()
        r = Registry(filename)
        controls.append(("replay-state-survives-restart", r.execute_once("key", {"request": "same"}) == "RECORDED_STATUS"))
        r.close()
    # Negative values are not silently relabeled as positive evidence.
    save_json(out / "conformance_cases.json", results)
    save_json(out / "positive_controls.json", [{"case": k, "passed": v} for k, v in controls])
    combos = [r for r in results if r["category"] == "admission-combination"]
    faults = [r for r in results if r["category"] == "fault"]
    summary = {"combinations": len(combos), "reference_ineligible": sum(not r["reference_accept"] for r in combos),
               "false_admissions": sum(r["observed_accept"] and not r["reference_accept"] for r in combos),
               "valid_admitted": sum(r["observed_accept"] and r["reference_accept"] for r in combos),
               "fault_cases": len(faults), "faults_accepted": sum(r["observed_accept"] for r in faults),
               "positive_controls": len(controls), "controls_passed": sum(v for _, v in controls)}
    need_all = all(r["observed_accept"] == r["reference_accept"] for r in results) and all(v for _, v in controls)
    assert need_all, "Conformance or positive-control failure; inspect raw case records."
    return summary


def scaling(out):
    rows, summary = [], []
    for n in CONFIG["scaling_sites"]:
        q = Profile([f"site-{i:03d}" for i in range(n)])
        # Warm interpreter/crypto paths; signed decision creation is setup.
        for s in q.sites:
            q.admit(q.decisions[s], s)
        for rep in range(CONFIG["scaling_repetitions"]):
            start = time.perf_counter_ns()
            for s in q.sites:
                q.admit(q.decisions[s], s)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            rows.append({"sites": n, "repetition": rep, "admission_batch_ms": elapsed})
        vals = [r["admission_batch_ms"] for r in rows if r["sites"] == n]
        # These are actual serialized fixture bytes, not estimated wire traffic.
        fixture_bytes = sum(len(canonical(q.decisions[s])) for s in q.sites)
        manifest_bytes = len(canonical(q.study))
        summary.append({"sites": n, "median_ms": statistics.median(vals),
                        "p05_ms": float(np.quantile(vals, .05)), "p95_ms": float(np.quantile(vals, .95)),
                        "signed_decision_fixture_bytes": fixture_bytes, "manifest_bytes": manifest_bytes,
                        "full_manifest_fanout_bytes": n * manifest_bytes})
        q.registry.close()
    write_csv(out / "admission_scaling_raw.csv", rows)
    write_csv(out / "admission_scaling_summary.csv", summary)
    return summary


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def synthetic_data(seed, regime):
    rng = np.random.default_rng(seed)
    beta = np.array([.8, -.6, .5, .3, -.4, .2], dtype=np.float64)
    sites = []
    for k in range(CONFIG["sites"]):
        shift = 0 if regime == "IID" else (k - 4.5) / 3
        intercept = -.7 + (0 if regime == "IID" else .8 * (k - 4.5) / 4.5)
        subsets = []
        for name in ["train", "validation", "test"]:
            n = CONFIG[name + "_per_site"]
            x = rng.normal(size=(n, CONFIG["features"]))
            x[:, :2] += shift
            y = rng.binomial(1, sigmoid(x @ beta + intercept)).astype(np.float64)
            subsets.append((np.column_stack([x, np.ones(n)]), y))
        sites.append(subsets)
    return sites


def update(w, x, y):
    w = w.copy()
    for _ in range(CONFIG["local_epochs"]):
        penalty = CONFIG["l2"] * w
        penalty[-1] = 0
        w -= CONFIG["eta"] * (x.T @ (sigmoid(x @ w) - y) / len(y) + penalty)
    return w


def fit(sites, method):
    w = np.zeros(CONFIG["features"] + 1, dtype=np.float64)
    curves = []
    for cycle in range(1, CONFIG["rounds_or_cycles"] + 1):
        if method == "FedAvg":
            # A fixed left-to-right reduction, never Python unordered sets.
            total = np.zeros_like(w)
            count = 0
            for data in sites:
                x, y = data[0]
                total += len(y) * update(w, x, y)
                count += len(y)
            w = total / count
        else:
            order = sites if method == "Sequential-forward" else list(reversed(sites))
            for data in order:
                w = update(w, *data[0])
        errs = [np.mean((sigmoid(data[1][0] @ w) - data[1][1]) ** 2) for data in sites]
        curves.append(float(np.mean(errs)))
    return w, curves


def learning(out):
    rows, curves, consistency = [], [], []
    for regime in CONFIG["regimes"]:
        for seed in CONFIG["data_seeds"]:
            sites = synthetic_data(seed, regime)
            weights = {}
            for method in CONFIG["methods"]:
                w, trajectory = fit(sites, method)
                weights[method] = w
                for cycle, score in enumerate(trajectory, 1):
                    curves.append({"regime": regime, "seed": seed, "method": method, "cycle": cycle,
                                   "total_local_gradient_steps": cycle * CONFIG["sites"] * CONFIG["local_epochs"],
                                   "validation_brier": score})
                for k, data in enumerate(sites):
                    x, y = data[2]
                    pred = sigmoid(x @ w)
                    rows.append({"regime": regime, "seed": seed, "method": method, "site": k,
                                 "test_brier": float(np.mean((pred - y) ** 2)),
                                 "test_accuracy": float(np.mean((pred >= .5) == y)),
                                 "test_auroc": float(roc_auc_score(y, pred)),
                                 "test_prevalence": float(np.mean(y))})
            # Repeating the identical trainer is a repeatability check. It does
            # not implement or compare static-registry/catalog coordination arms.
            repeat_w, _ = fit(sites, "FedAvg")
            reference_w = weights["FedAvg"]
            diffs = [abs(np.mean((sigmoid(data[2][0] @ repeat_w) - data[2][1]) ** 2)
                         - np.mean((sigmoid(data[2][0] @ reference_w) - data[2][1]) ** 2)) for data in sites]
            consistency.append({"regime": regime, "seed": seed,
                                "maximum_site_brier_difference": float(max(diffs)),
                                "identical_coefficient_bytes": repeat_w.tobytes() == reference_w.tobytes()})
    write_csv(out / "learning_site_metrics.csv", rows)
    write_csv(out / "learning_validation_curves.csv", curves)
    save_json(out / "matched_input_consistency.json", consistency)
    summary = []
    for regime in CONFIG["regimes"]:
        for method in CONFIG["methods"]:
            selected = [r for r in rows if r["regime"] == regime and r["method"] == method]
            item = {"regime": regime, "method": method}
            for metric in ["test_brier", "test_accuracy", "test_auroc"]:
                seed_means = [float(np.mean([r[metric] for r in selected if r["seed"] == seed]))
                              for seed in CONFIG["data_seeds"]]
                item[metric + "_mean"] = float(np.mean(seed_means))
                item[metric + "_sd"] = float(np.std(seed_means, ddof=1))
            first_hits = []
            for seed in CONFIG["data_seeds"]:
                hits = [r["cycle"] for r in curves if r["regime"] == regime and r["method"] == method
                        and r["seed"] == seed and r["validation_brier"] <= CONFIG["validation_brier_target"]]
                if hits:
                    first_hits.append(min(hits))
            item["target_reached_seeds"] = len(first_hits)
            item["first_target_cycle_median_among_reached"] = statistics.median(first_hits) if first_hits else None
            summary.append(item)
    save_json(out / "learning_summary.json", summary)
    return summary, consistency


def figures(out, learning_summary, scaling_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((out / "learning_validation_curves.csv").open()))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.1), constrained_layout=True)
    colors = {"FedAvg": "#146A98", "Sequential-forward": "#B85D14", "Sequential-reverse": "#397F52"}
    styles = {"FedAvg": "-", "Sequential-forward": "--", "Sequential-reverse": ":"}
    for ax, regime, letter in zip(axes[:2], CONFIG["regimes"], ["a", "b"]):
        for method in CONFIG["methods"]:
            matrix = np.array([[float(r["validation_brier"]) for r in rows if r["regime"] == regime
                                and r["method"] == method and int(r["seed"]) == seed]
                               for seed in CONFIG["data_seeds"]])
            x = np.arange(1, CONFIG["rounds_or_cycles"] + 1) * CONFIG["sites"] * CONFIG["local_epochs"]
            avg, sd = matrix.mean(0), matrix.std(0, ddof=1)
            ax.plot(x, avg, label=method, color=colors[method], lw=1.8, linestyle=styles[method])
            ax.fill_between(x, avg - sd, avg + sd, color=colors[method], alpha=.12, linewidth=0)
        ax.axhline(.20, color="#888888", linestyle="--", lw=.8)
        title = f"({letter}) IID synthetic sites" if regime == "IID" else f"({letter}) Heterogeneous sites"
        ax.set(title=title, xlabel="Total local gradient steps", ylabel="Validation Brier score")
        ax.set_ylim(.16, .255)
        ax.grid(alpha=.17)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=12, frameon=False)
    ss = scaling_summary
    median = np.array([r["median_ms"] for r in ss])
    error = np.array([median - [r["p05_ms"] for r in ss], np.array([r["p95_ms"] for r in ss]) - median])
    axes[2].errorbar([r["sites"] for r in ss], median, yerr=error, fmt="o-", capsize=3, color="#146A98")
    axes[2].set(title="(c) Local admission checks", xlabel="Number of synthetic sites",
                ylabel="Batch verification time (ms)", xticks=[5, 10, 20, 50])
    axes[2].grid(alpha=.17)
    fig.savefig(out / "synthetic_results.pdf")
    fig.savefig(out / "synthetic_results.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Freeze the configuration on disk before observing any experiment outcome.
    save_json(out / "config.json", CONFIG)
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "scipy", "scikit-learn", "cryptography", "rfc8785", "jsonschema", "matplotlib"]}
    save_json(out / "environment.json", {"python": sys.version, "platform": platform.platform(),
              "packages": versions, "processor": platform.processor(),
              "timing_clock": "perf_counter_ns", "linear_algebra_threads_requested": 1,
              "limitations": "One process, shared host, no network/hospital/secure aggregation/DP benchmark."})
    report = {"config_digest": digest(CONFIG), "conformance": conformance(out), "scaling": scaling(out)}
    report["learning"], report["matched_input"] = learning(out)
    figures(out, report["learning"], report["scaling"])
    save_json(out / "summary.json", report)
    print(json.dumps({"conformance": report["conformance"], "scaling": report["scaling"],
                      "learning": report["learning"], "matched_input_max_brier_difference":
                      max(r["maximum_site_brier_difference"] for r in report["matched_input"])}, indent=2))


if __name__ == "__main__":
    main()
