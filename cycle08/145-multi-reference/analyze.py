"""Independent aggregation experiment using verbatim official per-reference scorer."""
import json,time,hashlib,platform,sys,resource
from pathlib import Path
import official_evaluate as s
R=Path(__file__).resolve().parent
start=time.perf_counter()
rows=json.loads((R/'formal.json').read_text()); protocol=json.loads((R/'protocol145.json').read_text())
for n,d in protocol['inputs'].items(): assert hashlib.sha256((R/n).read_bytes()).hexdigest()==d
out=[]
for r in rows:
 gs=[g['text'] for g in r['gold_answers'] if s.normalize_answer(g['text'])] or ['']
 vals=[[s.compute_exact(g,r['prediction']),s.compute_f1(g,r['prediction'])] for g in gs]
 unique={}
 for g,v in zip(gs,vals):unique.setdefault(s.normalize_answer(g),v)
 policies={'first':vals[0], 'mean':[sum(v[k] for v in vals)/len(vals) for k in range(2)],'max':[max(v[k] for v in vals) for k in range(2)],'normalized_unique_mean':[sum(v[k] for v in unique.values())/len(unique) for k in range(2)]}
 out.append(dict(id=r['id'],prediction=r['prediction'],references=gs,scores=vals,unique_count=len(unique),policies=policies))
summary={'n':len(out),'metrics':{p:{m:100*sum(r['policies'][p][k] for r in out)/len(out) for k,m in enumerate(['EM','F1'])} for p in out[0]['policies']},'reference_counts':{str(n):sum(len(r['references'])==n for r in out) for n in sorted({len(r['references']) for r in out})},'unique_counts':{str(n):sum(r['unique_count']==n for r in out) for n in sorted({r['unique_count'] for r in out})},'rescues':{m:sum(r['policies']['max'][k]>r['policies']['first'][k] for r in out) for k,m in enumerate(['EM','F1'])},'first_last_changed':{m:sum(r['scores'][0][k]!=r['scores'][-1][k] for r in out) for k,m in enumerate(['EM','F1'])}}
for n,v in [('reference_rows.json',out),('reference_results.json',summary),('analysis_env.json',{'seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'platform':platform.platform(),'python':sys.version})]: (R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,indent=2))
