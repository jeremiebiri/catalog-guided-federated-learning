"""Integrated synthetic catalog -> authorization -> training -> lineage profile.

One trusted host, one SQLite registry/status authority, no network or privacy
protocol. Snapshot bytes and model tensors are real generated artifacts.
"""
from __future__ import annotations
import io
import json
import hashlib
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from jsonschema import Draft202012Validator

from protocol import Profile, Keys, Reject, NOW, canonical, digest, need
from run_experiments import update, sigmoid

TARGET = {"theme": "cardiology", "outcome": "mortality_365d", "window": 365,
          "population": "adult", "schema": "synthetic-v1"}
ALIASES = {"heart": "cardiology", "cardiovascular": "cardiology",
           "death_1y": "mortality_365d", "one_year_death": "mortality_365d"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_bytes(w):
    a = np.asarray(w, dtype='<f8')
    need(a.shape == (7,) and np.isfinite(a).all(), "tensor-interface")
    return a.tobytes()


def save_model(directory, w):
    data = tensor_bytes(w); h = sha(data)
    folder = Path(directory) / 'models'; folder.mkdir(exist_ok=True)
    path = folder / (h + '.bin')
    if path.exists():
        need(path.read_bytes() == data, 'content-address-collision')
    else:
        path.write_bytes(data)
    return h


def load_model(directory, h):
    data = (Path(directory) / 'models' / (h + '.bin')).read_bytes()
    need(sha(data) == h and len(data) == 56, 'model-byte-mismatch')
    w = np.frombuffer(data, dtype='<f8').copy()
    tensor_bytes(w)
    return w


def read_snapshot(path, expected=None):
    # Hash and parse the SAME read buffer: no second path lookup for training.
    data = Path(path).read_bytes(); h = sha(data)
    need(expected is None or h == expected, 'snapshot-byte-mismatch')
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        definitions = json.loads(str(z['definitions'].item()))
        values = {k: z[k].copy() for k in ['train_x','train_y','test_x','test_y']}
    need(values['train_x'].shape[1] == 7 and np.isfinite(values['train_x']).all(), 'snapshot-interface')
    return h, definitions, values


def canonical_record(record):
    return {k: ALIASES.get(v, v) if isinstance(v, str) else v for k,v in record.items()}


def discover(records, strategy):
    if strategy == 'registry-all':
        return sorted(records)
    if strategy == 'keyword':
        return sorted(s for s,r in records.items()
                      if r.get('theme') == 'cardiology' and r.get('outcome') == 'mortality_365d')
    need(strategy == 'semantic', 'unknown-discovery-strategy')
    # Missing metadata stays a candidate for local review; known conflicts fail.
    inverse = {k: {} for k in TARGET}
    for site, record in records.items():
        for k,v in canonical_record(record).items():
            inverse[k].setdefault(v,set()).add(site)
    candidates = set(records)
    for k,wanted in TARGET.items():
        candidates &= inverse[k].get(wanted,set()) | inverse[k].get(None,set())
    return sorted(candidates)


class AtomicLedger:
    """Status epochs, job claims and model heads share one trusted SQL authority."""
    def __init__(self, filename):
        self.db = sqlite3.connect(str(filename), isolation_level=None, timeout=20)
        self.db.execute('CREATE TABLE IF NOT EXISTS authority(study TEXT PRIMARY KEY,status TEXT,epoch INTEGER)')
        self.db.execute('CREATE TABLE IF NOT EXISTS jobs(job TEXT PRIMARY KEY,study TEXT,fp TEXT,epoch INTEGER,status TEXT,output TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS records(study TEXT,round_no INTEGER,body TEXT,PRIMARY KEY(study,round_no))')
        self.db.execute('CREATE TABLE IF NOT EXISTS order_log(seq INTEGER PRIMARY KEY AUTOINCREMENT,study TEXT,kind TEXT,epoch INTEGER)')

    def init(self, study):
        self.db.execute('INSERT INTO authority VALUES(?,?,?)',(study,'active',0))

    def state(self, study):
        row = self.db.execute('SELECT status,epoch FROM authority WHERE study=?',(study,)).fetchone()
        need(row is not None, 'missing-authority-state')
        return row

    def reserve(self, study, job, fp):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            status,epoch = self.state(study); need(status == 'active','revoked-at-reserve')
            row = self.db.execute('SELECT fp,epoch,status,output FROM jobs WHERE job=?',(job,)).fetchone()
            if row:
                need(row[0] == fp,'job-key-conflict')
                answer = (row[2],row[1],row[3])
            else:
                self.db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?)',(job,study,fp,epoch,'reserved',None))
                answer = ('claimed',epoch,None)
            self.db.execute('COMMIT'); return answer
        except Exception:
            self.db.execute('ROLLBACK'); raise

    def complete(self, study, job, epoch, output):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            need(self.state(study) == ('active',epoch),'stale-execution-epoch')
            row = self.db.execute('SELECT status FROM jobs WHERE job=? AND study=?',(job,study)).fetchone()
            need(row == ('reserved',),'job-not-reserved')
            self.db.execute("UPDATE jobs SET status='completed',output=? WHERE job=?",(output,job))
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK'); raise

    def revoke(self, study):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            status,epoch = self.state(study)
            self.db.execute("UPDATE authority SET status='revoked',epoch=? WHERE study=?",(epoch+1,study))
            self.db.execute('INSERT INTO order_log(study,kind,epoch) VALUES(?,?,?)',(study,'revoke',epoch+1))
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK'); raise

    def commit(self, study, previous, parent, round_no, proposal, epoch, job_outputs):
        cid = digest(proposal)
        self.db.execute('BEGIN IMMEDIATE')
        try:
            need(self.state(study) == ('active',epoch),'revoked-or-epoch-changed')
            head = self.db.execute('SELECT model,commit_id,round_no FROM heads WHERE study=?',(study,)).fetchone()
            need(head == (parent,previous,round_no-1),'stale-registry-head')
            for job,expected in job_outputs.items():
                row = self.db.execute('SELECT status,output,epoch FROM jobs WHERE job=? AND study=?',(job,study)).fetchone()
                need(row == ('completed',expected,epoch),'missing-or-uncommitted-contribution')
            self.db.execute('INSERT INTO records VALUES(?,?,?)',(study,round_no,json.dumps(proposal,sort_keys=True)))
            self.db.execute('UPDATE heads SET model=?,commit_id=?,round_no=? WHERE study=?',
                            (proposal['body']['output'],cid,round_no,study))
            self.db.execute('INSERT INTO order_log(study,kind,epoch) VALUES(?,?,?)',(study,'commit',epoch))
            self.db.execute('COMMIT'); return cid
        except Exception:
            self.db.execute('ROLLBACK'); raise

    def close(self):
        self.db.close()


class Pipeline:
    def __init__(self, directory, root, paths):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.root=Path(root);self.paths=dict(paths);self.sites=sorted(paths)
        need(len(self.sites)>=3,'insufficient-eligible-sites')
        self.dbfile=self.directory/'registry.sqlite'
        self.p=Profile(self.sites,str(self.dbfile))
        self.p.registry.db.execute('DELETE FROM heads')
        self.p.task.update({'profile':'integrated-synthetic-0.2','semantics':TARGET,'rounds':10})
        self.bound={s:read_snapshot(f)[0] for s,f in paths.items()}
        for s in self.sites:
            self.p.bindings[s]['snapshot']=self.bound[s]
        self.p.decisions={s:self.p.decision(s) for s in self.sites}
        self.p.study.update({'task_digest':digest(self.p.task),
                             'decision_digests':[digest(self.p.decisions[s]['body']) for s in self.sites],
                             'initial_model_digest':save_model(self.directory,np.zeros(7)),
                             'max_rounds':10})
        self.p.study_digest=digest(self.p.study)
        self.p.approvals={name:self.p.keys.sign({'subject':self.p.study_digest,'role':name,
                                               'issued_at':NOW-100,'expires_at':NOW+1000},name)
                          for name in [*self.sites,'study-authority']}
        self.p.registry.create(self.p.study_digest,self.p.study['initial_model_digest'])
        self.ledger=AtomicLedger(self.dbfile);self.ledger.init(self.p.study_digest)
        self.status_calls=0;original=self.p.status.get
        def count_status(*args,**kwargs):
            self.status_calls+=1
            return original(*args,**kwargs)
        self.p.status.get=count_status
        context={'task':self.p.task,'study':self.p.study,'decisions':self.p.decisions,'approvals':self.p.approvals,
                 'public_keys':{n:k.public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()
                                for n,k in self.p.keys.public.items()},
                 'snapshots':{s:{'path':str(f.relative_to(self.root)),'sha256':self.bound[s]} for s,f in paths.items()}}
        (self.directory/'context.json').write_text(json.dumps(context,indent=2))

    def prepare(self, round_no, attempt=0, hook=None):
        start=time.perf_counter();control=0.;training=0.
        d=self.p.descriptor(round_no,attempt)
        tick=time.perf_counter();body=self.p.guard(d);control+=time.perf_counter()-tick
        w=load_model(self.directory,body['input_model_digest'])
        claims={};job_outputs={};local=[];epoch=None
        for site in self.sites:
            tick=time.perf_counter()
            self.p.admit(self.p.decisions[site],site)
            h,definitions,data=read_snapshot(self.paths[site],self.bound[site])
            need(all(definitions[k]==v for k,v in TARGET.items()) and definitions['allowed'],'local-semantic-or-policy-mismatch')
            job=digest([self.p.study_digest,round_no,attempt,site])
            fp=digest([digest(body),h,body['input_model_digest']])
            state,lease,recorded=self.ledger.reserve(self.p.study_digest,job,fp)
            need(state=='claimed','duplicate-job-no-second-training')
            epoch=lease if epoch is None else epoch;need(epoch==lease,'mixed-policy-epochs')
            control+=time.perf_counter()-tick
            tick=time.perf_counter();new_w=update(w,data['train_x'],data['train_y']);training+=time.perf_counter()-tick
            if hook:hook('after-training',site,self.paths[site])
            tick=time.perf_counter()
            # Verify the registered file again before releasing this update.
            read_snapshot(self.paths[site],self.bound[site])
            out=save_model(self.directory,new_w)
            self.ledger.complete(self.p.study_digest,job,lease,out)
            claim={'site':site,'study':self.p.study_digest,'descriptor':digest(body),'snapshot':h,
                   'input':body['input_model_digest'],'output':out,'n':len(data['train_y']),'job':job,'epoch':lease}
            claims[site]=self.p.keys.sign(claim,site);job_outputs[job]=out
            local.append((site,len(data['train_y']),new_w))
            control+=time.perf_counter()-tick
        aggregate=np.zeros(7);total=0
        for site,n,new_w in local:aggregate+=n*new_w;total+=n
        aggregate/=total
        output=save_model(self.directory,aggregate)
        proposal={'study':self.p.study_digest,'descriptor':d,'parent':body['input_model_digest'],
                  'previous':body['expected_previous_commit_digest'],'round':round_no,'epoch':epoch,
                  'output':output,'contributions':claims}
        pd=digest(proposal)
        acknowledgments={site:self.p.keys.sign({'proposal':pd,'site':site},site) for site in self.sites}
        envelope={'body':proposal,'acknowledgments':acknowledgments,
                  'coordinator_signature':self.p.keys.sign({'proposal':pd},'coordinator')}
        return {'envelope':envelope,'jobs':job_outputs,'epoch':epoch,'control_s':control,
                'training_s':training,'elapsed_s':time.perf_counter()-start}

    def validate_prepared(self, prepared):
        proposal=prepared['envelope'];b=proposal['body'];d=b['descriptor']
        descriptor=self.p.guard(d)
        need(b['study']==self.p.study_digest,'commit-study-binding')
        need(b['parent']==descriptor['input_model_digest']
             and b['previous']==descriptor['expected_previous_commit_digest']
             and b['round']==descriptor['round_number'],'commit-descriptor-bindings')
        need(set(descriptor['roster'])==set(self.sites),'integrated-profile-full-roster')
        need(b['epoch']==prepared['epoch'],'commit-epoch-binding')
        pd=digest(b)
        need(self.p.keys.verify(proposal['coordinator_signature'],'coordinator')=={'proposal':pd},'coordinator-proposal')
        expected=np.zeros(7);count=0;expected_jobs={}
        for site in self.sites:
            need(site in b['contributions'] and site in proposal['acknowledgments'],'missing-contribution-or-ack')
            claim=self.p.keys.verify(b['contributions'][site],site)
            need(claim['site']==site and claim['study']==self.p.study_digest and claim['snapshot']==self.bound[site]
                 and claim['input']==b['parent'] and claim['descriptor']==digest(d['body'])
                 and claim['epoch']==b['epoch'],'contribution-bindings')
            need(self.p.keys.verify(proposal['acknowledgments'][site],site)=={'proposal':pd,'site':site},'wrong-ack')
            _,_,snapshot=read_snapshot(self.paths[site],self.bound[site])
            need(claim['n']==len(snapshot['train_y']) and claim['n']>0,'contribution-weight')
            need(claim['job']==digest([self.p.study_digest,b['round'],descriptor['attempt_number'],site]),'contribution-job')
            expected_jobs[claim['job']]=claim['output']
            expected+=claim['n']*load_model(self.directory,claim['output']);count+=claim['n']
        need(set(b['contributions'])==set(self.sites),'unapproved-contributor')
        need(prepared['jobs']==expected_jobs,'contribution-ledger-bindings')
        expected/=count
        need(tensor_bytes(expected)==tensor_bytes(load_model(self.directory,b['output'])),'aggregate-tensor-mismatch')
        return (self.p.study_digest,b['previous'],b['parent'],b['round'],proposal,
                prepared['epoch'],prepared['jobs'])

    def commit_prepared(self, prepared):
        return self.ledger.commit(*self.validate_prepared(prepared))

    def run(self, rounds=10):
        totals={'control_ms':0.,'training_ms':0.,'commits':0}
        for r in range(rounds):
            prepared=self.prepare(r)
            t=time.perf_counter();self.commit_prepared(prepared)
            totals['control_ms']+=1000*(prepared['control_s']+time.perf_counter()-t)
            totals['training_ms']+=1000*prepared['training_s'];totals['commits']+=1
        totals['status_queries']=self.status_calls
        totals['final_digest']=self.p.registry.head(self.p.study_digest)[0]
        return load_model(self.directory,totals['final_digest']),totals

    def close(self):
        self.ledger.close();self.p.registry.close()


@lru_cache(maxsize=1)
def commit_validator():
    path=Path(__file__).resolve().parents[1]/'schemas'/'integrated-commit.schema.json'
    schema=json.loads(path.read_text());Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def audit(directory, root):
    directory=Path(directory);root=Path(root)
    c=json.loads((directory/'context.json').read_text());study=c['study'];sid=digest(study)
    keys=Keys([]);keys.public={n:Ed25519PublicKey.from_public_bytes(bytes.fromhex(v)) for n,v in c['public_keys'].items()}
    for site in [*study['authorized_sites'],'study-authority']:
        a=keys.verify(c['approvals'][site],site);need(a['subject']==sid and a['role']==site,'audit-approval')
    need(study['task_digest']==digest(c['task']),'audit-task')
    need(study['decision_digests']==[digest(c['decisions'][s]['body']) for s in study['authorized_sites']],'audit-decisions-manifest')
    for s in study['authorized_sites']:
        e=keys.verify(c['decisions'][s],s)
        need(e['site_id']==s and e['snapshot']==c['snapshots'][s]['sha256']
             and e['task_digest']==digest(c['task']) and all(v['status']=='pass' for v in e['dimensions'].values()),'audit-decision')
    db=sqlite3.connect(directory/'registry.sqlite')
    rows=db.execute('SELECT round_no,body FROM records WHERE study=? ORDER BY round_no',(sid,)).fetchall()
    model=study['initial_model_digest'];commit='0'*64
    load_model(directory,model)
    for expected_round,(r,text) in enumerate(rows):
        env=json.loads(text);b=env['body'];pd=digest(b)
        need(commit_validator().is_valid(env),'audit-commit-schema')
        need(r==expected_round and b['round']==r and b['study']==sid
             and b['parent']==model and b['previous']==commit,'audit-parent-chain')
        d=keys.verify(b['descriptor'],'coordinator')
        need(d['study_digest']==sid and d['input_model_digest']==model and d['round_number']==r
             and d['expected_previous_commit_digest']==commit
             and set(d['roster'])==set(study['authorized_sites']),'audit-descriptor')
        need(set(b['contributions'])==set(study['authorized_sites']),'audit-roster')
        need(keys.verify(env['coordinator_signature'],'coordinator')=={'proposal':pd},'audit-signature')
        average=np.zeros(7);count=0
        for site in study['authorized_sites']:
            e=keys.verify(b['contributions'][site],site)
            need(e['site']==site and e['study']==sid and e['descriptor']==digest(d) and e['epoch']==b['epoch']
                 and e['input']==model and e['snapshot']==c['snapshots'][site]['sha256'],'audit-contribution')
            path=(root/c['snapshots'][site]['path']).resolve();need(path.is_relative_to(root.resolve()),'audit-path')
            _,_,snapshot=read_snapshot(path,e['snapshot'])
            need(e['n']==len(snapshot['train_y']) and e['n']>0,'audit-weight')
            need(keys.verify(env['acknowledgments'][site],site)=={'proposal':pd,'site':site},'audit-ack')
            average+=e['n']*load_model(directory,e['output']);count+=e['n']
        average/=count
        need(tensor_bytes(average)==tensor_bytes(load_model(directory,b['output'])),'audit-output')
        model=b['output'];commit=digest(env)
    head=db.execute('SELECT model,commit_id,round_no FROM heads WHERE study=?',(sid,)).fetchone();db.close()
    need(head==(model,commit,len(rows)-1),'audit-final-head')
    return len(rows)
