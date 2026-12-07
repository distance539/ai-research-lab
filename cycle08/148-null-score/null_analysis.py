"""Frozen-logit descriptive analysis; no threshold fitting."""
import json,statistics,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
rows=[]
for group,name in [('answerable','answerable_formal.json'),('unanswerable','formal.json')]:
 for r in json.loads((R/name).read_text()):
  u,v=r['start_logits'],r['end_logits'];ix=r['context_tokens']
  best=max(u[s]+v[e] for s in ix for e in ix if s<=e<s+30)
  null=u[0]+v[0];margin=null-best
  shifted=max((u[s]+5)+(v[e]+5) for s in ix for e in ix if s<=e<s+30)
  rows.append(dict(id=r['id'],group=group,article=r['article_sha256'],null=null,best=best,margin=margin,shifted_null=null+10,shifted_margin=null+10-shifted,reject=margin>0))
def auc(key):
 a=[r[key] for r in rows if r['group']=='answerable'];b=[r[key] for r in rows if r['group']=='unanswerable']
 return sum((y>x)+0.5*(y==x) for x in a for y in b)/(len(a)*len(b))
result={'n':len(rows),'auc':{k:auc(k) for k in ['null','margin']},'groups':{},'shift_max_error':max(abs(r['margin']-r['shifted_margin']) for r in rows)}
for g in ['answerable','unanswerable']:
 rr=[r for r in rows if r['group']==g]
 result['groups'][g]={'n':len(rr),'reject_at_zero':sum(r['reject'] for r in rr),'articles':len({r['article'] for r in rr}),**{k:dict(min=min(r[k] for r in rr),median=statistics.median(r[k] for r in rr),max=max(r[k] for r in rr)) for k in ['null','best','margin']}}
for n,x in [('null_rows.json',rows),('null_results.json',result)]: (R/n).write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(result,indent=2))
