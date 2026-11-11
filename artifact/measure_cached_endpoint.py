"""Fixed-checkpoint comparison of norm-only, explicit-direction and cached-logit tests.

No training, search, factor tuning or test-set selection is performed. Primary
timings are uninstrumented paired runs. Component timings are separate runs
and include timer overhead; they are not substituted for primary totals.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as fn

from measure_full_pair_rule import build, load_images, ALPHA, QBAR, CHECKPOINT_SHA256, REPOSITORY_ROOT

HERE=Path(__file__).resolve().parent
POLICIES=('norm_only','full_pair_explicit','full_pair_cached')


def margins(logits, winner):
    return logits.gather(1,winner[:,None])-logits


def cached_slack(logits, previous_logits, pair_norm, length, q):
    """Use the current winner at both times, even when the old winner differs."""
    winner=logits.argmax(1)
    current=margins(logits,winner)
    previous=margins(previous_logits,winner)
    slack=current-q*q*previous-q*pair_norm[winner]*length[:,None]
    return slack,current,winner


def accept(slack,current,winner):
    safe=(slack>0)&(current>0)
    safe.scatter_(1,winner[:,None],True)
    return safe.all(1)


def check(policy,logits,previous_logits,pair_norm,length,move,w_out,q=QBAR):
    if policy=='full_pair_cached':
        slack,current,winner=cached_slack(logits,previous_logits,pair_norm,length,q)
        return accept(slack,current,winner),slack
    winner=logits.argmax(1)
    current=margins(logits,winner)
    norms=pair_norm[winner]
    if policy=='norm_only':
        slack=current-q/(1-q)*norms*length[:,None]
    elif policy=='full_pair_explicit':
        # Preserve the explicit-direction computation for the comparator.
        direction=move/length.clamp_min(1e-300)[:,None]
        projection=direction@w_out.T
        cosine=margins(projection,winner)/norms.clamp_min(1e-300)
        slack=current/(norms.clamp_min(1e-300))-(q-cosine*q*q)/(1-q*q)*length[:,None]
        slack=torch.where(norms==0,current,slack)
    else:
        raise ValueError(policy)
    return accept(slack,current,winner),slack


@torch.no_grad()
def verify_trace(inputs,model,horizon):
    damped,u_weight,u_bias,w_out,b_out,pair_norm=model
    injection=ALPHA*(inputs@u_weight.T+u_bias)
    state=torch.zeros(inputs.shape[0],damped.shape[0],dtype=torch.float64)
    previous_logits=b_out.expand(inputs.shape[0],-1)
    steps={p:torch.full((len(inputs),),-1,dtype=torch.int64) for p in POLICIES}
    outputs={p:torch.full_like(steps[p],-1) for p in POLICIES}
    disagreement_count=0
    examples=[]
    max_slack_error=0.
    closest_slack=float('inf')
    for k in range(1,horizon+1):
        previous=state
        state=fn.relu(state@damped.T+injection)
        move=state-previous
        length=move.norm(dim=1)
        logits=state@w_out.T+b_out
        winner=logits.argmax(1)
        results={p:check(p,logits,previous_logits,pair_norm,length,move,w_out) for p in POLICIES}
        for policy,(hit,_) in results.items():
            fresh=hit&(steps[policy]<0)
            steps[policy][fresh]=k
            outputs[policy][fresh]=winner[fresh]
        different=results['full_pair_explicit'][0]!=results['full_pair_cached'][0]
        disagreement_count+=int(different.sum())
        if different.any() and len(examples)<20:
            examples.extend({'step':k,'image':int(i)} for i in different.nonzero().flatten()[:20-len(examples)])
        # Put both slack formulas into the same unnormalized units.
        old=results['full_pair_explicit'][1]*pair_norm[winner]*(1-QBAR*QBAR)
        new=results['full_pair_cached'][1]
        mask=torch.ones_like(new,dtype=torch.bool)
        mask.scatter_(1,winner[:,None],False)
        max_slack_error=max(max_slack_error,float((old-new)[mask].abs().max()))
        closest_slack=min(closest_slack,float(new[mask].abs().min()))
        previous_logits=logits
    reference=logits.argmax(1)
    summary={p:{'mean_index':float(steps[p].double().mean()),
                'median_index':float(steps[p].double().median()),
                'coverage':float((steps[p]>0).double().mean()),
                'reference_differences':int((outputs[p]!=reference).sum())} for p in POLICIES}
    return {'policies':summary,'all_step_decision_differences':disagreement_count,
            'difference_examples':examples,
            'acceptance_index_differences':int((steps['full_pair_explicit']!=steps['full_pair_cached']).sum()),
            'cached_never_later_than_norm_only':bool((steps['full_pair_cached']<=steps['norm_only']).all()),
            'max_abs_common_unit_slack_difference':max_slack_error,
            'minimum_absolute_cached_competitor_slack':closest_slack}


@torch.no_grad()
def timed_run(policy,inputs,model,batch_size,budget,instrument=False):
    damped,u_weight,u_bias,w_out,b_out,pair_norm=model
    parts={'iteration':0.,'readout':0.,'check':0.}
    start=time.perf_counter()
    for begin in range(0,len(inputs),batch_size):
        active=inputs[begin:begin+batch_size]
        injection=ALPHA*(active@u_weight.T+u_bias)
        state=torch.zeros(len(active),damped.shape[0],dtype=torch.float64)
        previous_logits=b_out.expand(len(active),-1) if policy=='full_pair_cached' else None
        for k in range(1,budget+1):
            if instrument: tick=time.perf_counter()
            previous=state
            state=fn.relu(state@damped.T+injection)
            if instrument:
                parts['iteration']+=time.perf_counter()-tick
                tick=time.perf_counter()
            logits=state@w_out.T+b_out
            if instrument:
                parts['readout']+=time.perf_counter()-tick
                tick=time.perf_counter()
            move=state-previous
            length=move.norm(dim=1)
            hit,_=check(policy,logits,previous_logits,pair_norm,length,move,w_out)
            if instrument: parts['check']+=time.perf_counter()-tick
            if k==budget and not bool(hit.all()):
                raise RuntimeError('Budget exhausted before every test passed')
            keep=~hit
            if not bool(keep.any()): break
            state=state[keep]
            injection=injection[keep]
            if policy=='full_pair_cached': previous_logits=logits[keep]
    total=time.perf_counter()-start
    parts['other']=total-sum(parts.values())
    parts['total']=total
    return parts


def benchmark(inputs,model,args,instrument=False):
    records={p:[] for p in POLICIES}
    for r in range(args.warmups+args.repeats):
        shift=r%len(POLICIES)
        for policy in POLICIES[shift:]+POLICIES[:shift]:
            row=timed_run(policy,inputs,model,args.batch_size,args.budget,instrument)
            if r>=args.warmups: records[policy].append(row)
    result={p:{'median':statistics.median(row['total'] for row in rows),
               'raw':rows} for p,rows in records.items()}
    if instrument:
        for p,rows in records.items():
            result[p]['component_medians']={key:statistics.median(row[key] for row in rows)
                                            for key in rows[0]}
    for p in POLICIES[1:]:
        result[p]['paired_speedup_over_norm_only']=statistics.median(
            a['total']/b['total'] for a,b in zip(records['norm_only'],records[p]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=REPOSITORY_ROOT/'monotone_op_net/mnist_fc_model_trained.pt')
    parser.add_argument('--data',type=Path,default=REPOSITORY_ROOT/'data_mnist')
    parser.add_argument('--images',type=int,default=10000)
    parser.add_argument('--horizon',type=int,default=300)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--budget',type=int,default=60)
    parser.add_argument('--threads',type=int,default=24)
    parser.add_argument('--warmups',type=int,default=2)
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--output',type=Path,default=HERE/'artifacts/mondeq_cached_endpoint.json')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(False)
    model=build(args.checkpoint)
    inputs=load_images(args.data,args.images)
    pair_norm=torch.cdist(model[3],model[3])
    model=(*model,pair_norm)
    print('Checking all states on the fixed trace.',flush=True)
    trace=verify_trace(inputs,model,args.horizon)
    if trace['all_step_decision_differences'] or trace['acceptance_index_differences']:
        raise RuntimeError(f'Inspect fp64 differences before timing: {trace}')
    if any(row['coverage']!=1.0 for row in trace['policies'].values()):
        raise RuntimeError(f'Incomplete acceptance coverage: {trace}')
    print('Trace agrees. Running uninstrumented paired timing.',flush=True)
    primary=benchmark(inputs,model,args)
    print('Running separate component instrumentation.',flush=True)
    components=benchmark(inputs,model,args,instrument=True)
    record={'checkpoint_sha256':CHECKPOINT_SHA256,'qbar':QBAR,'alpha':ALPHA,
            'protocol':{'images':args.images,'horizon':args.horizon,'batch_size':args.batch_size,
                        'budget':args.budget,'warmups':args.warmups,'repeats':args.repeats,
                        'order':'cyclic rotation across the three policies',
                        'initial_logits':'z(0)=b_out, included in startup; no matrix product',
                        'unit':'seconds per complete test-set workload; excludes reusable model setup',
                        'component_scope':'iteration=F; readout=current logits; check=increment and '
                        'test, including explicit direction product; other=startup, compaction and timers',
                        'primary_and_components':'separate runs; component timers perturb execution'},
            'environment':{'python':platform.python_version(),'torch':torch.__version__,
                           'numpy':np.__version__,'platform':platform.platform(),
                           'threads':torch.get_num_threads(),'device':'cpu','dtype':'float64'},
            'trace':trace,'primary_timing':primary,'instrumented_timing':components,
            'scope':'Classical endpoint baseline only. Ordinary fp64 execution, not a trajectory certificate.',
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'trace':trace,'primary_medians':{p:primary[p]['median'] for p in POLICIES},
                      'cached_speedup':primary['full_pair_cached']['paired_speedup_over_norm_only']},indent=2))


if __name__=='__main__': main()
