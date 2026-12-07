"""Independent exhaustive arithmetic and rank-sum audit; no analysis import."""
import json,hashlib,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
read=lambda n:json.loads((R/n).read_text())
p=read('protocol148.json')
for n,d in p['inputs'].items(): assert hashlib.sha256((R/n).read_bytes()).hexdigest()==d,n
out=read('null_rows.json');source=read('answerable_formal.json')+read('formal.json')
assert len(out)==len(source)==256
for a,b in zip(source,out):
 assert a['id']==b['id']
 candidates=[]
 for i in a['context_tokens']:
  for j in a['context_tokens']:
   if 0<=j-i<30:candidates.append(a['start_logits'][i]+a['end_logits'][j])
 best=sorted(candidates)[-1];null=sum([a['start_logits'][0],a['end_logits'][0]])
 assert best==a['score']==b['best'] and null==b['null'] and null-best==b['margin']
 assert abs(b['shifted_margin']-b['margin'])<1e-10 and b['reject']==(null>best)
res=read('null_results.json');rank_auc={}
for key in ['null','margin']:
 vals=sorted(out,key=lambda r:r[key]);rank_sum=0;i=0
 while i<len(vals):
  j=i+1
  while j<len(vals) and vals[j][key]==vals[i][key]:j+=1
  rank_sum+=sum(r['group']=='unanswerable' for r in vals[i:j])*(i+1+j)/2;i=j
 rank_auc[key]=(rank_sum-128*129/2)/(128*128)
 assert rank_auc[key]==res['auc'][key]
for g,stats in res['groups'].items():
 rr=[x for x in out if x['group']==g];assert stats['reject_at_zero']==sum(x['margin']>0 for x in rr)
 for key in ['null','best','margin']:
  vv=sorted(x[key] for x in rr);assert stats[key]==dict(min=vv[0],median=(vv[63]+vv[64])/2,max=vv[-1])
report=dict(status='passed',rows=256,pairs=16384,rank_auc=rank_auc,input_hashes=p['inputs'],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),human_review=False)
(R/'null_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
