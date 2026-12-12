"""Independent stdlib check: imports neither run nor windows."""
import json,hashlib
from pathlib import Path
R=Path(__file__).parent
load=lambda n:json.loads((R/n).read_text())
rows=load('window_rows.json');base=load('formal.json');s=load('window_summary.json');checks=0
assert [r['id'] for r in rows]==load('selected.json');checks+=1
for r,b in zip(rows,base):
 assert r['context_sha256']==b['context_sha256'];assert r['gold_answers']==b['gold_answers'];checks+=2
 w=r['windows'][0];assert [w['offsets'][i] for i in w['context_tokens']]==[b['offsets'][i] for i in b['context_tokens']];checks+=1
 for j,g in enumerate(r['gold_answers']):
  a=g['answer_start'];z=a+len(g['text'])
  for k,w in enumerate(r['windows']):
   pairs=[(i,w['offsets'][i]) for i in w['context_tokens']];v=min(x[0] for _,x in pairs)<=a and max(x[1] for _,x in pairs)>=z
   starts=[i for i,x in pairs if x[0]==a];ends=[i for i,x in pairs if x[1]==z];l=bool([1 for i in starts for e in ends if 0<=e-i<30]);assert v==r['visible'][j][k];assert l==r['legal'][j][k];checks+=2
for field in ['visible','legal']:
 first=sum(any(f[0] for f in r[field]) for r in rows);all_=sum(any(True in f for f in r[field]) for r in rows)
 assert s[field]==dict(first=first,all=all_,gain=all_-first,reference_first=sum(f[0] for r in rows for f in r[field]),reference_all=sum(True in f for r in rows for f in r[field]));checks+=5
assert s['all_features']==sum(len(r['windows']) for r in rows);assert s['first_tokens']==sum(r['windows'][0]['input_tokens'] for r in rows);assert s['all_tokens']==sum(w['input_tokens'] for r in rows for w in r['windows']);checks+=3
result={'status':'passed','checks':checks,'human_review':False,'sha256':{n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['window_rows.json','window_summary.json','formal.json','selected.json','check_windows.py']}};(R/'window_check.json').write_text(json.dumps(result,indent=2));print(result)
