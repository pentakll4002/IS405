"""Identical serial and distributed sequential mining: popularity + first-order transitions.
Run from any directory. Spark uses RDD reduceByKey and joins; no neural training claims.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import time

ROOT = Path(__file__).resolve().parents[1]


def parse(line, sep):
    try:
        u, i, rating, ts = line.strip().split(sep)
        u, i, rating, ts = int(u), int(i), float(rating), int(ts)
        if u <= 0 or i <= 0 or ts < 0 or not math.isfinite(rating) or not 1 <= rating <= 5:
            return None
        return u, i, ts
    except (ValueError, TypeError):
        return None


def history(events):
    # Latest timestamp per item; stable tie-breaking by numeric item ID.
    latest = {}
    for item, ts in events:
        latest[item] = max(ts, latest.get(item, ts))
    return tuple(i for i, _ in sorted(latest.items(), key=lambda v: (v[1], v[0])))


def transitions(seq):
    train = seq[:-2]
    return zip(train, train[1:])


def rank_user(seq, neighbors, popularity, k):
    # Validation is an observed input at test time, never used to fit counts.
    seen = set(seq[:-1]); target = seq[-1]
    pop = []
    for i in popularity:
        if i not in seen:
            pop.append(i)
            if len(pop) == k:
                break
    # Transition count gives same ordering as P(next|last). Break ties by
    # global training popularity rank, then ID. Zero-count items use popularity.
    # neighbors is already sorted by the caller.
    markov = []
    for i in neighbors:
        if i not in seen:
            markov.append(i)
            if len(markov) == k:
                break
    if len(markov) < k:
        used = seen | set(markov)
        for i in popularity:
            if i not in used:
                markov.append(i)
                if len(markov) == k:
                    break
    def rank(xs):
        return xs.index(target) + 1 if target in xs else 0
    return (target, rank(pop), rank(markov), pop, markov)


def summarize(rows, k, catalog):
    rows = sorted(rows, key=lambda x: x[0])
    if not rows:
        raise ValueError('No eligible test users')
    digest = hashlib.sha256()
    scores = {m: [0., 0., 0.] for m in ('popularity','markov')}
    cold = 0
    catalog = set(catalog)
    for u, (target, rp, rm, pop, markov) in rows:
        cold += target not in catalog
        digest.update((json.dumps([u,target,rp,rm,pop,markov], separators=(',',':'))+'\n').encode())
        for m,r in [('popularity',rp),('markov',rm)]:
            if r:
                scores[m][0] += 1
                scores[m][1] += 1/math.log2(r+1)
                scores[m][2] += 1/r
    return {'test_users':len(rows),'cold_targets':cold,'prediction_sha256':digest.hexdigest(),
            'metrics':{m:{f'HR@{k}':v[0]/len(rows), f'NDCG@{k}':v[1]/len(rows), f'MRR@{k}':v[2]/len(rows)} for m,v in scores.items()}}


def serial(path, sep, k):
    t = time.perf_counter(); grouped=defaultdict(list); raw=valid=0
    with path.open() as f:
        for line in f:
            raw += 1; x=parse(line,sep)
            if x is not None:
                valid += 1; u,i,ts=x; grouped[u].append((i,ts))
    seqs={u:history(v) for u,v in grouped.items()}
    unique=sum(map(len,seqs.values())); seqs={u:s for u,s in seqs.items() if len(s)>=5}
    clean=sum(map(len,seqs.values())); pre=time.perf_counter()-t; t=time.perf_counter()
    pop=Counter(i for s in seqs.values() for i in s[:-2]); trans=Counter(p for s in seqs.values() for p in transitions(s))
    order=sorted(pop,key=lambda i:(-pop[i],i)); pos={i:n for n,i in enumerate(order)}
    neigh=defaultdict(list)
    for (a,b),count in trans.items(): neigh[a].append((b,count))
    neigh={a:[b for b,c in sorted(v,key=lambda bc:(-bc[1],pos[bc[0]],bc[0]))] for a,v in neigh.items()}
    mine=time.perf_counter()-t; t=time.perf_counter()
    rows=[(u,rank_user(s,neigh.get(s[-2],()),order,k)) for u,s in seqs.items()]
    result=summarize(rows,k,order); evaluate=time.perf_counter()-t
    return dict(result,raw_rows=raw,valid_rows=valid,deduplicated_rows=unique,eligible_interactions=clean,
                train_interactions=sum(len(s)-2 for s in seqs.values()),train_catalog=len(order),transition_pairs=len(trans),
                stages_sec={'preprocessing':pre,'mining':mine,'ranking_evaluation':evaluate})


def spark_run(path, sep, k, master, partitions):
    from pyspark import SparkConf, SparkContext, StorageLevel
    conf=SparkConf().setAppName('IS405-Distributed-Sequential-Mining').setMaster(master)
    conf.set('spark.ui.enabled','true').set('spark.executor.memory','1g').set('spark.executor.cores','2')
    conf.set('spark.cores.max','4').set('spark.dynamicAllocation.enabled','false')
    events = ROOT / 'results' / 'events'
    events.mkdir(parents=True, exist_ok=True)
    conf.set('spark.eventLog.enabled','true').set('spark.eventLog.dir',events.as_uri()).set('spark.eventLog.compress','false')
    if master.startswith('spark://127.0.0.1:'):
        conf.set('spark.driver.host','127.0.0.1').set('spark.driver.bindAddress','127.0.0.1')
    t0=time.perf_counter(); sc=SparkContext(conf=conf); sc.setLogLevel('WARN')
    startup=time.perf_counter()-t0
    try:
        t=time.perf_counter(); lines=sc.textFile(str(path),minPartitions=partitions).persist(StorageLevel.MEMORY_AND_DISK)
        raw=lines.count(); parsed=lines.map(lambda l:parse(l,sep)).filter(lambda x:x is not None).persist(StorageLevel.MEMORY_AND_DISK)
        valid=parsed.count(); lines.unpersist()
        allseq=parsed.map(lambda x:(x[0],(x[1],x[2]))).groupByKey(partitions).mapValues(history).persist(StorageLevel.MEMORY_AND_DISK)
        unique=allseq.values().map(len).sum()
        seqs=allseq.filter(lambda kv:len(kv[1])>=5).persist(StorageLevel.MEMORY_AND_DISK)
        users=seqs.count(); clean=seqs.values().map(len).sum(); allseq.unpersist(); parsed.unpersist()
        pre=time.perf_counter()-t; t=time.perf_counter()
        pop=seqs.values().flatMap(lambda s:((i,1) for i in s[:-2])).reduceByKey(lambda a,b:a+b,partitions)
        order=[i for i,c in sorted(pop.collect(),key=lambda ic:(-ic[1],ic[0]))]
        bp=sc.broadcast(order); bpos=sc.broadcast({i:n for n,i in enumerate(order)})
        trans=seqs.values().flatMap(lambda s:((p,1) for p in transitions(s))).reduceByKey(lambda a,b:a+b,partitions).persist(StorageLevel.MEMORY_AND_DISK)
        pairs=trans.count()
        def sort_neighbors(v):
            pos=bpos.value
            return [b for b,c in sorted(v,key=lambda bc:(-bc[1],pos[bc[0]],bc[0]))]
        neighbors=trans.map(lambda pc:(pc[0][0],(pc[0][1],pc[1]))).groupByKey(partitions).mapValues(sort_neighbors).persist(StorageLevel.MEMORY_AND_DISK)
        neighbors.count(); mine=time.perf_counter()-t; t=time.perf_counter()
        # Shuffle join by last observed item: transition table stays distributed.
        joined=seqs.map(lambda us:(us[1][-2],us)).leftOuterJoin(neighbors,partitions)
        def score(kv):
            (u,s),n=kv[1]
            return u,rank_user(s,n or (),bp.value,k)
        rows=joined.map(score).collect()
        result=summarize(rows,k,order); evaluate=time.perf_counter()-t
        return dict(result,raw_rows=raw,valid_rows=valid,deduplicated_rows=int(unique),eligible_interactions=int(clean),
                    train_interactions=int(clean-2*users),train_catalog=len(order),transition_pairs=pairs,
                    stages_sec={'preprocessing':pre,'mining':mine,'ranking_evaluation':evaluate},spark_startup_sec=startup,
                    spark_version=sc.version,spark_application_id=sc.applicationId,actual_master=sc.master,
                    actual_sequence_partitions=seqs.getNumPartitions())
    finally:
        sc.stop()


def event_evidence(app_id):
    tasks=Counter()
    for path in (ROOT/'results/events').glob(app_id+'*'):
        if not path.is_file():
            continue
        with path.open() as f:
            for line in f:
                try:
                    e=json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get('Event')=='SparkListenerTaskEnd' and e.get('Task End Reason',{}).get('Reason')=='Success':
                    tasks[str(e['Task Info']['Executor ID'])]+=1
    return dict(sorted(tasks.items()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['ml100k','ml1m'],required=True)
    p.add_argument('--engine',choices=['serial','spark'],required=True)
    p.add_argument('--master',default='local[4]'); p.add_argument('--partitions',type=int,default=8)
    p.add_argument('--k',type=int,default=10); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.k<1 or a.partitions<1: p.error('k and partitions must be positive')
    path,sep=(ROOT/'src/ml-100k/u.data','\t') if a.dataset=='ml100k' else (ROOT/'src/ml-1m/ratings.dat','::')
    if not path.is_file(): p.error(f'Input file missing: {path}')
    t=time.perf_counter()
    result=serial(path,sep,a.k) if a.engine=='serial' else spark_run(path,sep,a.k,a.master,a.partitions)
    result.update(dataset=a.dataset,engine=a.engine,master=a.master if a.engine=='spark' else 'serial',k=a.k,
                  partitions=a.partitions if a.engine=='spark' else 1,wall_sec=time.perf_counter()-t,
                  python=platform.python_version(),platform=platform.platform(),host=platform.node(),
                  input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),protocol='course-v1')
    result['work_sec']=sum(result['stages_sec'].values())
    if a.engine=='spark':
        result['successful_tasks_by_executor']=event_evidence(result['spark_application_id'])
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
