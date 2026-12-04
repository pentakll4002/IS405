"""Create paper tables from verified run JSON; never synthesize Spark results."""
import csv
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
DATASETS=['ml100k','ml1m']
LABEL={'ml100k':'ML-100K','ml1m':'ML-1M'}

def load(name):
    p=OUT/(name+'.json')
    return json.loads(p.read_text()) if p.exists() else None

def equivalent(a,b):
    keys=['protocol','dataset','input_sha256','k','prediction_sha256','test_users','cold_targets',
          'raw_rows','valid_rows','deduplicated_rows','eligible_interactions','train_interactions','train_catalog','transition_pairs']
    return all(a.get(x)==b.get(x) for x in keys) and all(
        math.isclose(v,b['metrics'][m][k],rel_tol=1e-12,abs_tol=1e-12)
        for m, vals in a['metrics'].items() for k,v in vals.items())

def main():
    metric_rows=[]; runtime=[]; stats=[]; complete=True
    for ds in DATASETS:
        ref=load('reference_serial_'+ds); serial=load('serial_'+ds); spark=load('cluster_'+ds)
        a=serial or ref
        if not a: raise SystemExit('Missing serial reference: '+ds)
        if ref and serial and not equivalent(ref,serial): raise SystemExit('Serial reproduction mismatch: '+ds)
        if a['k']!=10 or a['dataset']!=ds: raise SystemExit('Unexpected evaluation config: '+ds)
        stats.append([LABEL[ds],a['raw_rows'],a['test_users'],a['train_interactions'],a['train_catalog'],a['transition_pairs']])
        for m in ['popularity','markov']:
            v=a['metrics'][m]; metric_rows.append([LABEL[ds],m.title(),v['HR@10'],v['NDCG@10'],v['MRR@10']])
        if not serial or not spark:
            complete=False; runtime.append([LABEL[ds],None,None,None,None,None,'Pending']); continue
        if not equivalent(serial,spark): raise SystemExit('Prediction or input mismatch: '+ds)
        if serial['host']!=spark['host'] or serial['platform']!=spark['platform'] or serial['python']!=spark['python']:
            raise SystemExit('Timing must be measured on the same host and Python version: '+ds)
        ids=[i for i,n in spark.get('successful_tasks_by_executor',{}).items() if i!='driver' and n>0]
        if not spark.get('actual_master','').startswith('spark://') or len(ids)<2:
            raise SystemExit('Need evidence of successful tasks on >=2 standalone executors: '+ds)
        runtime.append([LABEL[ds],serial['work_sec'],spark['work_sec'],serial['work_sec']/spark['work_sec'],serial['wall_sec'],spark['wall_sec'],'Match'])
    with (OUT/'course_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['dataset','model','HR@10','NDCG@10','MRR@10']); w.writerows(metric_rows)
    with (OUT/'course_runtime.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['dataset','serial_work_sec','spark_work_sec','speedup','serial_wall_sec','spark_wall_sec','verification']); w.writerows(runtime)
    def table(caption,cols,head,rows):
        return ('\\begin{table}[t]\n\\centering\\footnotesize\n\\caption{'+caption+'}\n\\begin{tabular}{'+cols+'}\n\\toprule\n'+' & '.join(head)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(str(x) for x in row)+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    def num(x): return '--' if x is None else f'{x:.2f}'
    latex=table('Preprocessing and mining statistics.','lrrrr',['Data','Rows','Users','Train rows','Pairs'],[[r[0],r[1],r[2],r[3],r[5]] for r in stats])
    latex+=table('Full-catalog recommendation accuracy (serial reference; Spark parity required).','llrrr',['Data','Model','HR@10','NDCG@10','MRR@10'],[[r[0],r[1],*[f'{x:.4f}' for x in r[2:]]] for r in metric_rows])
    latex+=table('Matched-host runtime (seconds); speedup = serial / Spark work time.','lrrrl',['Data','Serial','Spark','Speedup','Parity'],[[r[0],num(r[1]),num(r[2]),num(r[3]),r[6]] for r in runtime])
    if complete:
        latex+='All distributed runs matched serial predictions and used at least two non-driver executors with successful tasks. The CSV reports both work and wall time. Each timing is one measured run; overhead can outweigh parallelism at these data sizes.\\par\n'
        for label, serial_s, spark_s, speedup, serial_w, spark_w, status in runtime:
            trend='lower' if spark_s<serial_s else ('higher' if spark_s>serial_s else 'equal')
            latex+=f'On {label}, Spark work time was {spark_s:.2f} s versus {serial_s:.2f} s serial ({speedup:.2f}x speedup; {trend} runtime). Including startup and shutdown, wall times were {spark_w:.2f} s and {serial_w:.2f} s, respectively.\\par\n'
    else:
        latex+='\\textbf{Pending verification:} Standalone Spark results are not yet available for all datasets. No distributed speedup or equivalence claim is made for pending runs.\\par\n'
    (OUT/'course_tables.tex').write_text(latex)
    (OUT/'status.txt').write_text(('COMPLETE: Spark parity and two-executor evidence verified.' if complete else 'INCOMPLETE: run standalone Spark benchmark on both datasets.')+'\n')
    print((OUT/'status.txt').read_text())

if __name__=='__main__':main()
