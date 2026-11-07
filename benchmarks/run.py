"""Prepare fixed workloads, run concurrency sweeps, and plot saved results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import time
from urllib.request import Request, urlopen


def call(url, data=None):
    body = None if data is None else json.dumps(data).encode()
    with urlopen(Request(url, data=body, headers={'Content-Type':'application/json'}), timeout=1800) as response:
        return json.load(response)


def request(url, item):
    start = time.perf_counter()
    times, ids, done = [], [], None
    try:
        with urlopen(Request(url+'/generate', data=json.dumps(item).encode(),
                     headers={'Content-Type':'application/json'}), timeout=1800) as response:
            for line in response:
                event=json.loads(line)
                if event['type']=='token':
                    times.append(time.perf_counter()); ids.append(event['token_id'])
                elif event['type']=='done': done=event
                else: raise RuntimeError(event.get('message','Stream error'))
        if done is None or done['output_tokens']!=len(ids) or len(ids)!=item['max_new_tokens']:
            raise RuntimeError('Incomplete fixed-length response')
        return dict(success=True, token_ids=ids,
            latency=time.perf_counter()-start, ttft=times[0]-start,
            gaps=[b-a for a,b in zip(times,times[1:])], **done)
    except Exception as exc:
        return dict(success=False,error=str(exc),latency=time.perf_counter()-start)


def percentile(xs, q):
    if not xs: return None
    xs=sorted(xs); position=(len(xs)-1)*q; lower=int(position); upper=min(lower+1,len(xs)-1)
    return xs[lower]+(xs[upper]-xs[lower])*(position-lower)


def summary(rows, elapsed):
    good=[r for r in rows if r['success']]
    result=dict(attempted=len(rows),completed=len(good),failed=len(rows)-len(good),
        valid=len(good)==len(rows),seconds=elapsed,
        output_tps=sum(r['output_tokens'] for r in good)/elapsed,
        requests_per_second=len(good)/elapsed)
    for name in ['latency','ttft','gaps','queue_seconds','service_seconds']:
        xs=[v for r in good for v in (r[name] if name=='gaps' else [r[name]])]
        result[name]=dict(count=len(xs),p50=percentile(xs,.5),p95=percentile(xs,.95))
    return result


def prepare(args):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    source=Path(__file__).with_name('prompts.jsonl').read_bytes()
    texts=[json.loads(line)['text'] for line in source.splitlines()]
    rng=random.Random(1729)
    workloads={}
    for profile in ['short','mixed']:
        lengths=[(64,32)]*32 if profile=='short' else [(n,o) for n in [64,128,512,1024] for o in [16,32,64,128]]*2
        rng.shuffle(lengths)
        items=[]
        for i,(n,o) in enumerate(lengths):
            base=tokenizer.encode(f'Independent request {i}. '+texts[i%len(texts)],add_special_tokens=False)
            ids=(base*((n+len(base)-1)//len(base)))[:n]
            items.append(dict(token_ids=ids,max_new_tokens=o,ignore_eos=True))
        workloads[profile]=items
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(model_path=args.model_path,seed=1729,
        source_sha256=hashlib.sha256(source).hexdigest(),profiles=workloads),indent=2)+'\n')
    print(args.output,flush=True)


def bench(args):
    raw=args.workload.read_bytes(); items=json.loads(raw)['profiles'][args.profile]
    metadata=call(args.url+'/metadata')
    for item in items:
        if len(item['token_ids'])+item['max_new_tokens']>metadata['max_context']:
            raise ValueError('Workload exceeds context limit')
    # Warm every workload shape before resetting peaks and recording runs.
    for item in items:
        row=request(args.url,item)
        if not row['success']: raise RuntimeError(row['error'])
    order=[]; rng=random.Random(42)
    for repeat in range(3):
        levels=[1,2,4,8,16];rng.shuffle(levels)
        order.extend((repeat,c) for c in levels)
    report=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),server=metadata,
        workload_sha256=hashlib.sha256(raw).hexdigest(),profile=args.profile,
        load='closed-loop; C concurrent clients; not an arrival-rate measurement',runs=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for repeat,c in order:
        call(args.url+'/reset-metrics',{})
        start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            rows=list(pool.map(lambda item:request(args.url,item),items))
        elapsed=time.perf_counter()-start
        run=dict(repeat=repeat,concurrency=c,summary=summary(rows,elapsed),requests=rows,
                 memory=call(args.url+'/metadata')['memory'])
        report['runs'].append(run)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:run[k] for k in ['repeat','concurrency','summary']}),flush=True)
        if not run['summary']['valid']: raise RuntimeError('Failed requests invalidate this run')


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=json.loads(args.report.read_text())
    if any(not r['summary']['valid'] for r in report['runs']): raise ValueError('Invalid runs')
    levels=[1,2,4,8,16]
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax,key,label in zip(axes,['output_tps','latency','ttft'],['Output tokens/s','Request p95 latency (s)','First-token p95 latency (s)']):
        groups=[[r['summary'][key] if key=='output_tps' else r['summary'][key]['p95']
                 for r in report['runs'] if r['concurrency']==c] for c in levels]
        y=[median(xs) for xs in groups]
        ax.errorbar(levels,y,yerr=[[m-min(xs) for m,xs in zip(y,groups)],
                    [max(xs)-m for m,xs in zip(y,groups)]],marker='o',capsize=3)
        ax.set(xlabel='Concurrent clients',ylabel=label,xticks=levels);ax.grid(alpha=.3)
    fig.suptitle(f"Commit 0, {report['profile']}: median across repeats, min/max bars; latency uses per-run p95")
    fig.savefig(args.output);print(args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--model-path',required=True);a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('bench');a.add_argument('--workload',type=Path,required=True);a.add_argument('--profile',choices=['short','mixed'],required=True)
    a.add_argument('--url',default='http://127.0.0.1:8080');a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('plot');a.add_argument('report',type=Path);a.add_argument('--output',type=Path,required=True)
    args=p.parse_args();{'prepare':prepare,'bench':bench,'plot':plot}[args.command](args)


if __name__=='__main__':main()
