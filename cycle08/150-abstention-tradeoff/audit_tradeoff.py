"""Independent exhaustive audit, imports neither optimizer nor ledger."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
read=lambda n:json.loads((R/n).read_text())
data=read('threshold_rows.json');checks=0
for scenario in read('tradeoff_results.json'):
 w=scenario['false_answer_cost'];s=data['selection'];cutoffs=sorted({x['margin'] for x in s});cutoffs.insert(0,cutoffs[0]-1)
 def loss(t):
  return sum((1 if x['answerable'] else 0) if x['margin']>t else ((1-x['em']) if x['answerable'] else w) for x in s)
 best=min(cutoffs,key=lambda t:(loss(t),t));assert best==scenario['selection']['threshold']
 for pool in ['selection','development']:
  rs=data[pool];v=scenario[pool];reject={x['id'] for x in rs if x['margin']>best};a={x['id'] for x in rs if x['answerable']};good={x['id'] for x in rs if x['answerable'] and x['em']};ids={x['id'] for x in rs};answered=ids-reject
  counts=dict(false_reject=len(a&reject),false_answer=len((ids-a)&answered),wrong_extraction=len((a-good)&answered),correct_answer=len(good&answered),correct_reject=len((ids-a)&reject))
  for k,n in counts.items():assert v[k]==n;checks+=1
  assert sum(counts.values())==len(rs);assert v['em']==100*(counts['correct_answer']+counts['correct_reject'])/len(rs);assert v['coverage']==len(answered)/len(rs);assert v['answered_error']==(len(answered-good)/len(answered) if answered else None);assert v['cost']==(counts['false_reject']+w*counts['false_answer']+counts['wrong_extraction'])/len(rs);checks+=5
 curve=next(c for c in read('tradeoff_curves.json') if c['weight']==w)['selection']
 for point in curve:assert point['cost']==loss(point['threshold'])/len(s);checks+=1
out=dict(status='passed',checks=checks,inputs={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['protocol150.json','threshold_rows.json','tradeoff_results.json','tradeoff_curves.json']},semantic_review=False)
(R/'tradeoff_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
