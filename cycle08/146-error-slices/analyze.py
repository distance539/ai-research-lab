"""Frozen development error slices; no semantic annotation or inference."""
import json,hashlib,time,platform,sys,resource
from pathlib import Path
import official_evaluate as s
R=Path(__file__).resolve().parent
t=time.perf_counter()
p=json.loads((R/'protocol146.json').read_text())
for n,h in p['inputs'].items(): assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
rows=[]
for r in json.loads((R/'formal.json').read_text()):
 gs=[g['text'] for g in r['gold_answers'] if s.normalize_answer(g['text'])] or ['']
 em=max(s.compute_exact(g,r['prediction']) for g in gs); f=max(s.compute_f1(g,r['prediction']) for g in gs)
 l=min(len(s.get_tokens(g)) for g in gs); n=len(r['context_tokens'])
 rows.append(dict(id=r['id'],article=r['article_sha256'],gold_length=l,context_length=n,answer_bin='1' if l==1 else '2-3' if l<=3 else '4+',input_bin='<=128' if n<=128 else '129-256' if n<=256 else '257+',EM=em,F1=f,partial=int(em==0 and f>0),zero=int(f==0)))
def agg(rs):
 return dict(n=len(rs),errors=sum(1-r['EM'] for r in rs),EM=100*sum(r['EM'] for r in rs)/len(rs),F1=100*sum(r['F1'] for r in rs)/len(rs),partial=sum(r['partial'] for r in rs),zero=sum(r['zero'] for r in rs))
slices={k:{v:agg([r for r in rows if r[k]==v]) for v in sorted(set(r[k] for r in rows))} for k in ['answer_bin','input_bin','article']}
result=dict(overall=agg(rows),slices=slices,article_macro_EM=sum(x['EM'] for x in slices['article'].values())/len(slices['article']))
for n,x in [('slice_rows.json',rows),('slice_results.json',result),('analysis_env.json',dict(seconds=time.perf_counter()-t,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=platform.platform(),python=sys.version))]: (R/n).write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(result,indent=2))
