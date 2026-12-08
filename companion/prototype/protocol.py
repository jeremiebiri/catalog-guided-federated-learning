"""Single-process reference prototype; no secure aggregation or clinical data.

JCS + detached compact JWS (EdDSA), signed nonce-bound status responses,
schema-checked eligibility, common-manifest approval, and a SQLite replay/head
ledger. The status authority and local bindings are simulated trusted services.
This code is for reproducible synthetic experiments, not hospital deployment.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import rfc8785
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator

DIMENSIONS = ("scientific", "technical", "governance", "operational")
NOW = 1800000000  # fixed synthetic clock; not a claimed execution timestamp
SKEW = 2
STATUS_LIFETIME = 10


class Reject(Exception):
    pass


def need(condition, reason):
    if not condition:
        raise Reject(reason)


def canonical(body):
    return rfc8785.dumps(body)


def digest(body):
    return hashlib.sha256(canonical(body)).hexdigest()


def b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def unb64(value):
    need(isinstance(value, str), "encoding")
    out = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    need(b64(out) == value, "noncanonical-base64")
    return out


def strict_loads(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "duplicate-json-key")
            result[key] = value
        return result
    def invalid_number(_):
        raise Reject("non-finite-json")
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid_number)


def timestamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seconds(value):
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        raise Reject("invalid-time")


class Keys:
    def __init__(self, names):
        self.private = {name: Ed25519PrivateKey.generate() for name in names}
        self.public = {name: key.public_key() for name, key in self.private.items()}

    def sign(self, body, issuer):
        protected = b64(canonical({"alg": "EdDSA", "kid": issuer}))
        payload = b64(canonical(body))
        sig = self.private[issuer].sign((protected + "." + payload).encode("ascii"))
        return {"body": copy.deepcopy(body), "jws": protected + ".." + b64(sig)}

    def verify(self, envelope, expected_issuer):
        try:
            need(set(envelope) == {"body", "jws"}, "envelope-fields")
            protected, detached, signature = envelope["jws"].split(".")
            need(detached == "", "not-detached-jws")
            header = strict_loads(unb64(protected))
            need(header == {"alg": "EdDSA", "kid": expected_issuer}, "signature-issuer-or-suite")
            need(expected_issuer in self.public, "untrusted-issuer")
            msg = (protected + "." + b64(canonical(envelope["body"]))).encode("ascii")
            self.public[expected_issuer].verify(unb64(signature), msg)
            return envelope["body"]
        except Reject:
            raise
        except (KeyError, ValueError, TypeError, InvalidSignature):
            raise Reject("invalid-signature")


class StatusAuthority:
    """An in-process online oracle, not a deployed distributed status service."""
    def __init__(self, keys):
        self.keys = keys
        self.states = {}
        self.available = True
        self.response_age = 3  # the verifier conservatively allows pairwise skew
        self.forced_nonce = None

    def get(self, subject, nonce, now):
        need(self.available, "status-unavailable")
        body = {"subject": subject, "nonce": self.forced_nonce or nonce,
                "status": self.states.get(subject, "active"),
                "issued_at": now - self.response_age,
                "expires_at": now - self.response_age + STATUS_LIFETIME}
        return self.keys.sign(body, "status-authority")

    def active(self, subject, now):
        nonce = secrets.token_hex(16)
        body = self.keys.verify(self.get(subject, nonce, now), "status-authority")
        need(body["subject"] == subject and body["nonce"] == nonce, "status-binding")
        need(body["issued_at"] + SKEW <= now < body["expires_at"] - SKEW,
             "status-freshness")
        need(body["status"] == "active", "status-not-active")


class Registry:
    """Single trusted SQLite authority; no claim of distributed consensus."""
    def __init__(self, filename=":memory:"):
        self.db = sqlite3.connect(filename, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS heads(study TEXT PRIMARY KEY, model TEXT, commit_id TEXT, round_no INTEGER)")
        self.db.execute("CREATE TABLE IF NOT EXISTS executions(key TEXT PRIMARY KEY, request TEXT, receipt TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, study TEXT, kind TEXT, payload TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS attempts(study TEXT, round_no INTEGER, attempt_no INTEGER, fingerprint TEXT, nonce TEXT, PRIMARY KEY(study,round_no,attempt_no), UNIQUE(study,nonce))")

    def create(self, study, model):
        self.db.execute("INSERT INTO heads VALUES(?,?,?,?)", (study, model, "0" * 64, -1))

    def head(self, study):
        row = self.db.execute("SELECT model,commit_id,round_no FROM heads WHERE study=?", (study,)).fetchone()
        need(row is not None, "unknown-study")
        return row

    def execute_once(self, key, request):
        fp = digest(request)
        old = self.db.execute("SELECT request FROM executions WHERE key=?", (key,)).fetchone()
        if old:
            need(old[0] == fp, "conflicting-execution-key")
            return "RECORDED_STATUS"  # no training or model bytes are returned
        self.db.execute("INSERT INTO executions VALUES(?,?,?)", (key, fp, "EXECUTED"))
        return "EXECUTED"

    def bind_attempt(self, descriptor):
        key = (descriptor["study_digest"], descriptor["round_number"], descriptor["attempt_number"])
        fp = digest(descriptor)
        old = self.db.execute("SELECT fingerprint,nonce FROM attempts WHERE study=? AND round_no=? AND attempt_no=?", key).fetchone()
        if old:
            need(old == (fp, descriptor["nonce"]), "attempt-descriptor-conflict")
            return
        try:
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,?)", (*key, fp, descriptor["nonce"]))
        except sqlite3.IntegrityError:
            raise Reject("cross-attempt-nonce-reuse")

    def commit(self, study, expected_head, model, round_no, commit_id):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            head = self.head(study)
            need(head[1] == expected_head and round_no == head[2] + 1, "fork-or-round-replay")
            self.db.execute("UPDATE heads SET model=?,commit_id=?,round_no=? WHERE study=?",
                            (model, commit_id, round_no, study))
            self.db.execute("INSERT INTO events(study,kind,payload) VALUES(?,?,?)",
                            (study, "committed", commit_id))
            self.db.execute("COMMIT")
        except Exception:
            self.db.execute("ROLLBACK")
            raise

    def close(self):
        self.db.close()


class Profile:
    def __init__(self, sites, registry_path=":memory:"):
        self.sites = list(sites)
        self.keys = Keys([*self.sites, "study-authority", "coordinator", "status-authority"])
        self.status = StatusAuthority(self.keys)
        self.registry = Registry(registry_path)
        root = Path(__file__).resolve().parents[1] / "schemas"
        self.validators = {name: Draft202012Validator(json.loads((root / f"{name}.schema.json").read_text()))
                           for name in ["eligibility-decision", "study-manifest", "round-descriptor"]}
        self.task = {"profile": "synthetic-prototype-0.1", "purpose": "synthetic-binary-classification",
                     "model": "logistic-regression", "feature_count": 6, "local_epochs": 2,
                     "cohort": "synthetic-only", "release": "restricted-aggregate"}
        self.bindings = {site: {"snapshot": digest([site, "synthetic-snapshot"]),
                               "catalog_version": "synthetic-v1", "rules_digest": digest("rules-v1")}
                         for site in self.sites}
        self.policy = {site: True for site in self.sites}
        self.decisions = {site: self.decision(site) for site in self.sites}
        self.study = {"study_id": "synthetic-study", "task_digest": digest(self.task),
                      "initial_model_digest": digest("zero-model"), "authorized_sites": self.sites,
                      "decision_digests": [digest(self.decisions[s]["body"]) for s in self.sites],
                      "cohort_rule_digest": digest("synthetic-cohort"),
                      "preprocessing_digest": digest("fixed-synthetic-scale"),
                      "weighting_mode": "encounter-weighted", "privacy_profile": "restricted-aggregate",
                      "minimum_survivors": min(3, len(self.sites)), "collusion_budget": 0,
                      "max_rounds": 50, "release_profile_digest": digest("synthetic-no-confidentiality-claim"),
                      "valid_from": timestamp(NOW - 100), "valid_until": timestamp(NOW + 1000)}
        self.study_digest = digest(self.study)
        self.approvals = {name: self.keys.sign({"subject": self.study_digest, "role": name,
                                               "issued_at": NOW - 100, "expires_at": NOW + 1000}, name)
                          for name in [*self.sites, "study-authority"]}
        self.registry.create(self.study_digest, self.study["initial_model_digest"])

    def schema(self, name, body):
        need(self.validators[name].is_valid(body), "schema:" + name)

    def decision(self, site, dimensions=None):
        body = {"decision_id": "decision-" + site, "site_id": site, "issuer": site,
                "task_digest": digest(self.task), **self.bindings[site],
                "issued_at": timestamp(NOW - 100), "expires_at": timestamp(NOW + 1000),
                "dimensions": {k: {"status": v, "evidence_ref": "local:synthetic:" + k}
                               for k, v in zip(DIMENSIONS, dimensions or ["pass"] * 4)}}
        return self.keys.sign(body, site)

    def admit(self, envelope, site, now=NOW):
        body = self.keys.verify(envelope, site)
        self.schema("eligibility-decision", body)
        need(body["site_id"] == site and body["issuer"] == site, "site-binding")
        need(body["task_digest"] == digest(self.task), "task-binding")
        need(all(body[k] == v for k, v in self.bindings[site].items()), "local-binding")
        need(seconds(body["issued_at"]) + SKEW <= now < seconds(body["expires_at"]) - SKEW,
             "decision-validity")
        self.status.active(digest(body), now)
        need(self.policy[site], "local-policy-denied")
        need(all(body["dimensions"][k]["status"] == "pass" for k in DIMENSIONS), "nonpass-dimension")
        return True

    def descriptor(self, round_no=0, attempt=0, roster=None):
        head = self.registry.head(self.study_digest)
        body = {"study_digest": self.study_digest, "round_number": round_no,
                "attempt_number": attempt, "nonce": secrets.token_hex(16),
                "roster": list(roster or self.sites), "input_model_digest": head[0],
                "expected_previous_commit_digest": head[1], "deadline": timestamp(NOW + 100)}
        return self.keys.sign(body, "coordinator")

    def guard(self, descriptor, now=NOW):
        d = self.keys.verify(descriptor, "coordinator")
        self.schema("study-manifest", self.study)
        self.schema("round-descriptor", d)
        need(digest(self.study) == self.study_digest and d["study_digest"] == self.study_digest,
             "study-binding")
        need(self.study["task_digest"] == digest(self.task), "approved-task-changed")
        need(seconds(self.study["valid_from"]) + SKEW <= now < seconds(self.study["valid_until"]) - SKEW,
             "study-validity")
        need(now < seconds(d["deadline"]) - SKEW, "deadline")
        need(set(d["roster"]) <= set(self.sites), "unapproved-roster")
        need(d["round_number"] < self.study["max_rounds"], "round-limit")
        head = self.registry.head(self.study_digest)
        need(d["input_model_digest"] == head[0] and d["expected_previous_commit_digest"] == head[1]
             and d["round_number"] == head[2] + 1, "model-lineage")
        self.status.active(self.study_digest, now)
        for name in [*self.sites, "study-authority"]:
            need(name in self.approvals, "missing-approval")
            approval = self.keys.verify(self.approvals[name], name)
            need(approval["subject"] == self.study_digest and approval["role"] == name,
                 "approval-binding")
            need(approval["issued_at"] + SKEW <= now < approval["expires_at"] - SKEW,
                 "approval-validity")
            self.status.active(digest(approval), now)
        need(self.study["decision_digests"] == [digest(self.decisions[s]["body"]) for s in self.sites],
             "decision-manifest-binding")
        for site in d["roster"]:
            self.admit(self.decisions[site], site, now)
        self.registry.bind_attempt(d)
        return d

    def start(self, descriptor, site, now=NOW):
        d = self.guard(descriptor, now)
        need(site in d["roster"], "site-not-selected")
        key = digest([self.study_digest, d["round_number"], d["attempt_number"], site])
        return self.registry.execute_once(key, d)

    def commit(self, descriptor, survivors, acks=None, validation_pass=True, now=NOW):
        d = self.guard(descriptor, now)
        need(set(survivors) <= set(d["roster"]) and len(set(survivors)) == len(survivors), "survivor-roster")
        need(len(survivors) >= self.study["minimum_survivors"], "insufficient-survivors")
        if self.study["privacy_profile"] == "protected-additive":
            # Necessary count condition only; not a secure-aggregation implementation.
            need(len(survivors) - self.study["collusion_budget"] >= 2, "peer-disclosure")
            raise Reject("secure-aggregation-not-implemented")
        need(self.study["privacy_profile"] == "restricted-aggregate", "unsupported-privacy-profile")
        need(validation_pass, "aggregate-validation")
        proposal = {"study": self.study_digest, "descriptor": digest(d), "survivors": sorted(survivors),
                    "parent": d["input_model_digest"], "output": digest([digest(d), sorted(survivors)])}
        acks = acks if acks is not None else {s: self.keys.sign(proposal, s) for s in survivors}
        for s in survivors:
            need(s in acks and self.keys.verify(acks[s], s) == proposal, "missing-or-wrong-ack")
        # Repeat live checks at this protected transition immediately before CAS.
        self.guard(descriptor, now)
        cid = digest(proposal)
        self.registry.commit(self.study_digest, d["expected_previous_commit_digest"],
                             proposal["output"], d["round_number"], cid)
        return cid
