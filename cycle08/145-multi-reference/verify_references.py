"""Does not import analysis or official scoring code."""
import json,re,string,collections,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
norm=lambda x:re.sub(r'\b(a|an|the)\b',' ',''.join(c for c in x.lower() if c not in string.punctuation)).split()
def score(g,p):
 a,b=norm(g),norm(p); hit=sum(min(a.count(t),b.count(t)) for t in set(a));return [int(a==b),2*hit/(len(a)+len(b)) if a and b else float(a==b)]
raw=json.loads((R/'formal.json').read_text()); rows=json.loads((R/'reference_rows.json').read_text()); sums=collections.defaultdict(lambda:[0,0]);pairs=0
for a,r in zip(raw,rows):
 assert a['id']==r['id'] and a['prediction']==r['prediction']
 gs=[g['text'] for g in a['gold_answers'] if norm(g['text'])] or ['']; assert gs==r['references']
 v=[score(g,a['prediction']) for g in gs];pairs+=len(v)
 assert all(abs(x-y)<1e-12 for xs,ys in zip(v,r['scores']) for x,y in zip(xs,ys))
 u={tuple(norm(g)):z for g,z in zip(gs,v)}
 expected={'first':v[0],'mean':[sum(z[k] for z in v)/len(v) for k in range(2)],'max':[max(z[k] for z in v) for k in range(2)],'normalized_unique_mean':[sum(z[k] for z in u.values())/len(u) for k in range(2)]}
 for p,vs in expected.items():
  for k,z in enumerate(vs): assert abs(z-r['policies'][p][k])<1e-12; sums[p][k]+=z
 for k in range(2): assert max(z[k] for z in v)==max(z[k] for z in list(reversed(v))+[v[0]])
result=json.loads((R/'reference_results.json').read_text())
for p,vs in sums.items():
 for k,m in enumerate(['EM','F1']): assert abs(100*vs[k]/len(rows)-result['metrics'][p][m])<1e-10
assert len(rows)==len(raw)==128
report={'passed':True,'questions':len(rows),'reference_pairs':pairs,'aggregation_cells':len(rows)*4*2,'max_reversal_duplicate_checks':256,'input_sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['formal.json','reference_rows.json','reference_results.json']}}
(R/'reference_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
