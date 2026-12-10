"""Independent per-row rational-weight audit, no analysis imports."""
import json,hashlib
from fractions import Fraction as F
from pathlib import Path
R=Path(__file__).resolve().parent
p=json.loads((R/'protocol151.json').read_text()); rows=json.loads((R/'threshold_rows.json').read_text())['development']; out=json.loads((R/'prevalence_results.json').read_text()); checks=0
assert len(rows)==256 and len({r['id'] for r in rows})==256
assert sum(r['answerable'] for r in rows)==128
for pi,v in zip(p['prevalence'],out['scenarios']):
 mix=F(str(pi)); ok=ans=err=fa=F(0)
 for r in rows:
  w=(1-mix)/128 if r['answerable'] else mix/128
  reject=r['margin']>p['threshold'];correct=(not r['answerable']) if reject else bool(r['answerable'] and r['em'])
  ok+=w*correct;ans+=w*(not reject);err+=w*(not reject and not correct);fa+=w*(not r['answerable'] and not reject)
 for key,val in dict(em=100*ok,coverage=ans,answered_error=err/ans,false_answer_mass=fa,false_answer_rate=F(8,128),false_reject_rate=F(30,128)).items():
  assert abs(v[key]-float(val))<1e-12,(pi,key);checks+=1
assert out['scenarios'][3]['em']==79.296875
result=dict(status='passed',checks=checks+3,method='independent per-row Fraction weighting',inputs={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['protocol151.json','threshold_rows.json','prevalence_results.json']},semantic_review=False)
(R/'prevalence_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
