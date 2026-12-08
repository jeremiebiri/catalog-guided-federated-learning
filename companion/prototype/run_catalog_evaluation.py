"""Synthetic catalog-quality evaluation and integrated execution checks.

python run_catalog_evaluation.py --output catalog_results
python run_catalog_evaluation.py --audit catalog_results/jobs/seed11_q0_semantic
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import csv
import json
import statistics
import time
import threading
import platform
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from protocol import Reject, digest
from run_experiments import sigmoid, update
from catalog_pipeline import (TARGET, ALIASES, Pipeline, AtomicLedger, discover,
                              canonical_record, read_snapshot, save_model, load_model,
                              tensor_bytes, sha, audit)

CONFIG={'profile':'integrated-synthetic-0.2','seeds':[11,23,37,53,71],
        'candidate_sites':40,'reference_scientifically_compatible':20,
        'reference_fully_eligible':16,'corruption_probabilities':[0,.15,.30],
        'strategies':['registry-all','keyword','semantic'],'rounds':10,'local_epochs':2,
        'train_per_site':80,'test_per_site':80,'features':6,'eta':.05,'l2':.001,
        'minimum_sites':3,'revocation_race_repetitions':20}


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def local_definitions(k):
    d=dict(TARGET);d['allowed']=not 16<=k<20
    if 20<=k<28:d.update(outcome='mortality_30d',window=30)
    elif 28<=k<34:d['population']='pediatric'
    elif k>=34:d.update(theme='renal',outcome='kidney_change')
    return d


def generate(seed,root):
    folder=root/'generated'/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);beta=np.array([.8,-.6,.5,.3,-.4,.2])
    paths={};defs={}
    for k in range(40):
        site=f'S{k:03d}';d=local_definitions(k);values={}
        shift=(k%16-7.5)/6;intercept=-.7+.8*(k%16-7.5)/7.5
        for part in ['train','test']:
            x=rng.normal(size=(80,6));x[:,:2]+=shift
            y=rng.binomial(1,sigmoid(x@beta+intercept)).astype(float)
            values[part+'_x']=np.column_stack([x,np.ones(80)]);values[part+'_y']=y
        path=folder/(site+'.npz')
        np.savez_compressed(path,definitions=json.dumps(d,sort_keys=True),**values)
        paths[site]=path;defs[site]=d
    return paths,defs


def make_catalog(seed,q,definitions):
    rng=np.random.default_rng(seed+9917);records={};correct=0;present=0
    themes=['cardiology','heart','cardiovascular'];outcomes=['mortality_365d','death_1y','one_year_death']
    for i,(site,d) in enumerate(sorted(definitions.items())):
        record={k:d[k] for k in TARGET}
        if record['theme']=='cardiology':record['theme']=themes[i%3]
        if record['outcome']=='mortality_365d':record['outcome']=outcomes[i%3]
        for field in TARGET:
            if rng.random()<q:
                if rng.random()<.5:record[field]=None
                else:
                    alternatives={'theme':'renal' if d[field]=='cardiology' else 'cardiology',
                                  'outcome':'readmission_30d' if d[field]=='mortality_365d' else 'mortality_365d',
                                  'window':30 if d[field]==365 else 365,
                                  'population':'pediatric' if d[field]=='adult' else 'adult',
                                  'schema':'synthetic-v2'}
                    record[field]=alternatives[field]
            if record[field] is not None:present+=1
            if canonical_record({field:record[field]})[field]==d[field]:correct+=1
        records[site]=record
    return records,{'field_accuracy':correct/200,'completeness':present/200}


def evaluate_job(root,paths,definitions,catalog,seed,q,strategy):
    folder=root/'jobs'/f'seed{seed}_q{int(q*100)}_{strategy}';folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();t=time.perf_counter();candidates=discover(catalog,strategy)
    discovery_ms=1000*(time.perf_counter()-t)
    true_science={s for s,d in definitions.items() if all(d[k]==v for k,v in TARGET.items())}
    true_eligible={f'S{k:03d}' for k in range(16)} # independently fixed reference panel
    selected=[];decisions=[];t=time.perf_counter()
    for site in candidates:
        h,d,data=read_snapshot(paths[site])
        scientific=all(d[k]==v for k,v in TARGET.items())
        allowed=bool(d['allowed']);admit=scientific and allowed
        if admit:selected.append(site)
        decisions.append({'site':site,'snapshot':h,'scientific':scientific,'governance':allowed,'eligible':admit})
    eligibility_ms=1000*(time.perf_counter()-t)
    dump(folder/'local_eligibility.json',decisions)
    row={'seed':seed,'corruption_probability':q,'strategy':strategy,'candidates':len(candidates),
         'science_precision':len(set(candidates)&true_science)/len(candidates) if candidates else None,
         'science_recall':len(set(candidates)&true_science)/20,
         'eligible_discovery_recall':len(set(candidates)&true_eligible)/16,
         'eligible_found':len(selected),'false_exclusions':len(true_eligible-set(selected)),
         'false_admissions':len(set(selected)-true_eligible),'local_checks':len(candidates),
         'discovery_ms':discovery_ms,'eligibility_ms':eligibility_ms,'approval_ms':0.,
         'control_ms':0.,'training_ms':0.,'audit_ms':0.,'status_queries':0,'approvals':0,
         'completed':False,'commits':0,'lineage_commits_verified':0,'test_brier':None,'test_auroc':None}
    if len(selected)>=3:
        t=time.perf_counter();pipe=Pipeline(folder,root,{s:paths[s] for s in selected})
        row['approval_ms']=1000*(time.perf_counter()-t);row['approvals']=len(selected)+1
        try:
            run_start=time.perf_counter()
            w,stats=pipe.run(10)
            row.update({k:stats[k] for k in ['control_ms','training_ms','status_queries','commits']})
            # All workflow work except the timed local gradient calls; includes
            # signature/proposal construction, tensor I/O and aggregation.
            row['control_ms']=1000*(time.perf_counter()-run_start)-row['training_ms']
            t=time.perf_counter();row['lineage_commits_verified']=audit(folder,root);row['audit_ms']=1000*(time.perf_counter()-t)
            # Evaluate on ALL 16 reference-eligible sites, including excluded sites.
            all_y=[];all_p=[]
            for site in sorted(true_eligible):
                h,d,data=read_snapshot(paths[site]);all_y.extend(data['test_y']);all_p.extend(sigmoid(data['test_x']@w))
            y=np.array(all_y);pred=np.array(all_p)
            row.update(completed=True,test_brier=float(np.mean((pred-y)**2)),test_auroc=float(roc_auc_score(y,pred)))
        finally:pipe.close()
    row['governance_ms']=row['discovery_ms']+row['eligibility_ms']+row['approval_ms']+row['control_ms']
    row['elapsed_ms']=1000*(time.perf_counter()-start)
    dump(folder/'job_summary.json',row)
    return row


def enforcement(root,paths):
    directory=root/'enforcement';directory.mkdir(exist_ok=True)
    rows=[]
    selected={s:paths[s] for s in sorted(paths)[:4]}
    def fixture(name):return Pipeline(directory/name,root,selected)
    def negative(name,fn):
        p=fixture(name);saved={f:f.read_bytes() for f in selected.values()}
        try:
            fn(p)
            rows.append({'case':name,'expected':'reject','observed':'accepted','passed':False})
        except Reject as e:rows.append({'case':name,'expected':'reject','observed':str(e),'passed':True})
        finally:
            p.close()
            for f,data in saved.items():f.write_bytes(data)
    def altered_start(p):
        f=next(iter(selected.values()));f.write_bytes(f.read_bytes()+b'changed');p.prepare(0)
    def altered_release(p):
        done=False
        def hook(phase,site,path):
            nonlocal done
            if not done:path.write_bytes(path.read_bytes()+b'changed');done=True
        p.prepare(0,hook=hook)
    def input_change(p):
        f=p.directory/'models'/(p.p.study['initial_model_digest']+'.bin');f.write_bytes(f.read_bytes()+b'bad');p.prepare(0)
    def revoked_start(p):p.ledger.revoke(p.p.study_digest);p.prepare(0)
    def revoked_commit(p):
        v=p.prepare(0);p.ledger.revoke(p.p.study_digest);p.commit_prepared(v)
    def changed_before_commit(p):
        v=p.prepare(0);f=next(iter(selected.values()));f.write_bytes(f.read_bytes()+b'changed');p.commit_prepared(v)
    def output_change(p):
        v=p.prepare(0);f=p.directory/'models'/(v['envelope']['body']['output']+'.bin');f.write_bytes(f.read_bytes()+b'bad');p.commit_prepared(v)
    def missing_ack(p):
        v=p.prepare(0);v['envelope']['acknowledgments'].pop(p.sites[0]);p.commit_prepared(v)
    def stale_head(p):
        a=p.prepare(0,0);b=p.prepare(0,1);p.commit_prepared(a);p.commit_prepared(b)
    def reseal(p,v):
        pd=digest(v['envelope']['body'])
        v['envelope']['coordinator_signature']=p.p.keys.sign({'proposal':pd},'coordinator')
        v['envelope']['acknowledgments']={s:p.p.keys.sign({'proposal':pd,'site':s},s) for s in p.sites}
    def mismatched_round(p):
        v=p.prepare(0);v['envelope']['body']['round']=2;reseal(p,v);p.commit_prepared(v)
    def invalid_weight(p):
        v=p.prepare(0);site=p.sites[0]
        claim=dict(v['envelope']['body']['contributions'][site]['body']);claim['n']=0
        v['envelope']['body']['contributions'][site]=p.p.keys.sign(claim,site)
        reseal(p,v);p.commit_prepared(v)
    for name,fn in [('snapshot-before-start',altered_start),('snapshot-before-update-release',altered_release),
                    ('input-model-bytes',input_change),('revoke-before-start',revoked_start),
                    ('revoke-after-training-before-commit',revoked_commit),('snapshot-before-commit',changed_before_commit),
                    ('output-model-bytes',output_change),('missing-acknowledgment',missing_ack),('stale-parent-attempt',stale_head),
                    ('descriptor-proposal-round-mismatch',mismatched_round),('invalid-contribution-weight',invalid_weight)]:negative(name,fn)
    p=fixture('lineage-tamper');v=p.prepare(0);p.commit_prepared(v)
    good=audit(p.directory,root)==1
    rows.append({'case':'valid-chain-audit','expected':'accept','observed':str(good),'passed':good})
    db=p.ledger.db;sid=p.p.study_digest
    original=db.execute('SELECT body FROM records WHERE study=?',(sid,)).fetchone()[0]
    altered=json.loads(original);altered['body']['parent']='f'*64
    db.execute('UPDATE records SET body=? WHERE study=?',(json.dumps(altered),sid))
    try:audit(p.directory,root);caught=False
    except Reject:caught=True
    rows.append({'case':'tampered-lineage-parent','expected':'reject','observed':str(caught),'passed':caught})
    db.execute('UPDATE records SET body=? WHERE study=?',(original,sid));p.close()

    # Two independent SQLite connections contend for the same execution key.
    p=fixture('concurrent-job');barrier=threading.Barrier(2)
    def reserve_worker(_):
        l=AtomicLedger(p.dbfile);barrier.wait();state,epoch,old=l.reserve(p.p.study_digest,'same-job','same-fingerprint')
        trained=state=='claimed'
        if trained:
            _,_,d=read_snapshot(next(iter(selected.values())))
            w=update(np.zeros(7),d['train_x'],d['train_y'])
            l.complete(p.p.study_digest,'same-job',epoch,sha(tensor_bytes(w)))
        l.close();return {'status':state,'trained':trained}
    with ThreadPoolExecutor(2) as pool:answers=list(pool.map(reserve_worker,range(2)))
    passed=sum(x['trained'] for x in answers)==1
    rows.append({'case':'concurrent-duplicate-training','expected':'one training invocation','observed':answers,'passed':passed})
    state=p.ledger.reserve(p.p.study_digest,'same-job','same-fingerprint')[0]
    rows.append({'case':'completed-job-retry','expected':'recorded completion','observed':state,'passed':state=='completed'})
    p.close()

    # Two fully prepared valid proposals share the same parent; exactly one wins.
    p=fixture('concurrent-commit');a=p.prepare(0,0);b=p.prepare(0,1)
    args=[p.validate_prepared(a),p.validate_prepared(b)];barrier=threading.Barrier(2)
    def commit_worker(i):
        l=AtomicLedger(p.dbfile);barrier.wait()
        try:l.commit(*args[i]);answer='committed'
        except Reject as e:answer=str(e)
        finally:l.close()
        return answer
    with ThreadPoolExecutor(2) as pool:answers=list(pool.map(commit_worker,range(2)))
    passed=answers.count('committed')==1 and audit(p.directory,root)==1
    rows.append({'case':'concurrent-same-parent-commit','expected':'one commit','observed':answers,'passed':passed});p.close()

    races=[]
    for i in range(20):
        p=fixture(f'revocation-race-{i}');v=p.prepare(0);args=p.validate_prepared(v);barrier=threading.Barrier(2)
        def action(kind):
            l=AtomicLedger(p.dbfile);barrier.wait()
            try:
                if kind=='revoke':l.revoke(p.p.study_digest);return 'revoked'
                l.commit(*args);return 'committed'
            except Reject as e:return str(e)
            finally:l.close()
        with ThreadPoolExecutor(2) as pool:answers=list(pool.map(action,['commit','revoke']))
        order=[x[0] for x in p.ledger.db.execute('SELECT kind FROM order_log ORDER BY seq')]
        valid=(answers[0]=='committed' and order==['commit','revoke']) or (answers[0]!='committed' and order==['revoke'])
        races.append({'run':i,'answers':answers,'event_order':order,'passed':valid});p.close()
    rows.append({'case':'twenty-revocation-commit-races','expected':'consistent SQL order','observed':sum(x['passed'] for x in races),'passed':all(x['passed'] for x in races)})
    dump(directory/'cases.json',rows);dump(directory/'race_orders.json',races)
    assert all(x['passed'] for x in rows),rows
    return {'cases':len(rows),'passed':sum(x['passed'] for x in rows),'negative_cases':sum(x['expected']=='reject' for x in rows),
            'race_trials':20,'race_consistent':sum(x['passed'] for x in races),
            'race_commit_first':sum(x['event_order']==['commit','revoke'] for x in races)}


def summarize(rows):
    summary=[]
    for q in CONFIG['corruption_probabilities']:
        for strategy in CONFIG['strategies']:
            selected=[r for r in rows if r['corruption_probability']==q and r['strategy']==strategy]
            item={'corruption_probability':q,'strategy':strategy,'runs':len(selected),'completed':sum(x['completed'] for x in selected)}
            for key in ['field_accuracy','completeness','eligible_discovery_recall','science_recall','science_precision','eligible_found','false_exclusions','local_checks','test_brier','test_auroc']:
                vals=[r[key] for r in selected if r[key] is not None]
                item[key+'_mean']=statistics.mean(vals) if vals else None
                item[key+'_sd']=statistics.stdev(vals) if len(vals)>1 else 0 if vals else None
            item['governance_ms_median']=statistics.median(x['governance_ms'] for x in selected)
            item['false_admissions_total']=sum(x['false_admissions'] for x in selected)
            summary.append(item)
    return summary


def plot(root,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(8.4,6.2),constrained_layout=True)
    panels=[('eligible_discovery_recall_mean','(a) Eligible-site discovery','Recall (16 eligible sites)'),
            ('local_checks_mean','(b) Local eligibility workload','Checks per task (40 candidates)'),
            ('test_brier_mean','(c) Prediction on fixed test panel','Test Brier (completed runs)'),
            ('completed','(d) Feasible execution','Completed runs out of five')]
    for strategy,color,style in zip(CONFIG['strategies'],['#555555','#A54F19','#146A98'],[':', '--','-']):
        ss=[x for x in summary if x['strategy']==strategy]
        for ax,(metric,title,label) in zip(axes.flat,panels):
            y=[x[metric] if x[metric] is not None else np.nan for x in ss]
            error_key=metric.replace('_mean','_sd') if metric.endswith('_mean') else None
            errors=[x[error_key] for x in ss] if error_key else None
            ax.errorbar([100*x['corruption_probability'] for x in ss],y,yerr=errors,
                        fmt=style+'o',label=strategy,color=color,capsize=3,linewidth=1.6)
            ax.set(title=title,xlabel='Per-field corruption probability (%)',ylabel=label,xticks=[0,15,30]);ax.grid(alpha=.16)
    axes[0,0].set_ylim(0,1.05);axes[1,0].set_ylim(.210,.228);axes[1,1].set_ylim(-.1,5.3)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(root/'catalog_results.pdf');fig.savefig(root/'catalog_results.png',dpi=200);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path(__file__).with_name('catalog_results'))
    parser.add_argument('--audit',type=Path);args=parser.parse_args()
    if args.audit:
        print('Verified commits:',audit(args.audit,args.audit.resolve().parents[1]));return
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True);dump(root/'config.json',CONFIG)
    dump(root/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),
         'packages':{name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','cryptography','rfc8785','jsonschema','matplotlib']},
         'threads':{key:os.environ.get(key) for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']},
         'clock':'time.perf_counter','hardware':'shared host; CPU model/affinity/exclusivity not controlled'})
    rows=[];first_paths=None
    for seed in CONFIG['seeds']:
        paths,definitions=generate(seed,root)
        if first_paths is None:first_paths=paths
        for q in CONFIG['corruption_probabilities']:
            catalog,quality=make_catalog(seed,q,definitions)
            dump(root/'generated'/f'seed{seed}'/f'catalog_q{int(q*100)}.json',catalog)
            order=list(CONFIG['strategies']);np.random.default_rng(seed+int(q*100)).shuffle(order)
            for strategy in order:
                row=evaluate_job(root,paths,definitions,catalog,seed,q,strategy);row.update(quality);rows.append(row)
                print(seed,q,strategy,'eligible',row['eligible_found'],'completed',row['completed'],flush=True)
    csvwrite(root/'catalog_job_metrics.csv',rows);summary=summarize(rows);dump(root/'catalog_summary.json',summary)
    enforcement_summary=enforcement(root,first_paths);dump(root/'enforcement_summary.json',enforcement_summary)
    plot(root,summary)
    report={'config':CONFIG,'summary':summary,'enforcement':enforcement_summary,
            'jobs':len(rows),'completed_jobs':sum(x['completed'] for x in rows),
            'verified_commits':sum(x['lineage_commits_verified'] for x in rows),
            'false_admissions':sum(x['false_admissions'] for x in rows)}
    dump(root/'report.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
