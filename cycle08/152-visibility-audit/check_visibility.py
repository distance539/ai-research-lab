"""Independent exhaustive span-set and interval audit; does not import visibility."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
raw=json.loads((R/'formal.json').read_text());got=json.loads((R/'visibility_rows.json').read_text());count=0
for r,a in zip(raw,got):
 assert r['id']==a['id'];idx=set(r['context_tokens']);off=r['offsets'];bounds={(off[s][0],off[e][1]) for s in idx for e in idx if 0<=e-s<30}
 lo=min(off[i][0] for i in idx);hi=max(off[i][1] for i in idx)
 for g,v in zip(r['gold_answers'],a['gold']):
  ends=(g['answer_start'],g['answer_start']+len(g['text']))
  assert v['visible']==(ends[0]>=lo and ends[1]<=hi)
  assert v['exact_span']==(ends in bounds);count+=2
 assert a['visible']==any(v['visible'] for v in a['gold'])
 assert a['exact_span']==any(v['exact_span'] for v in a['gold']);count+=2
s=json.loads((R/'visibility_summary.json').read_text())
for key,pred in [('visible',lambda x:x['visible']),('invisible',lambda x:not x['visible']),('exact_span',lambda x:x['exact_span']),('visible_no_exact_span',lambda x:x['visible'] and not x['exact_span'])]:
 subset=list(filter(pred,got));assert s['strata'][key]['n']==len(subset);assert s['strata'][key]['hits']==sum(x['exact'] for x in subset);count+=2
out={'status':'passed','checks':count,'human_review':False,'sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['formal.json','visibility_rows.json','visibility_summary.json','check_visibility.py']}}
(R/'visibility_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
