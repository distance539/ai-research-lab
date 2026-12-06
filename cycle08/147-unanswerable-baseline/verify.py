"""Independent 256 metrics and128 exhaustive argmax audit."""
import json,hashlib,re,string,collections
from pathlib import Path
R=Path(__file__).resolve().parent
load=lambda n:json.loads((R/n).read_text())
def norm(s):return re.sub(r'\b(?:a|an|the)\b',' ',''.join(c for c in s.lower() if c not in string.punctuation)).split()
def score(g,p):
 a,b=norm(g),norm(p);overlap=sum((collections.Counter(a)&collections.Counter(b)).values());return int(a==b),2*overlap/(len(a)+len(b)) if a and b else int(a==b)
expected={r['id']:r for r in load('metric_rows.json')};pool=load('pools.json');ids=[r['id'] for r in pool['development'] if not r['answerable']][:128];assert ids==load('selected.json');assert [r['id'] for r in load('formal.json')]==ids
assert not set(ids)&{r['id'] for k in ['selection','confirmation'] for r in pool[k]}
for name in ['formal.json','answerable_formal.json']:
 for r in load(name):
  e,f=zip(*(score(g['text'],r['prediction']) for g in r['gold_answers'] or [{'text':''}]))
  row=expected[r['id']];assert row['exact']==max(e) and abs(row['f1']-max(f))<1e-12
  assert row['raw_nonempty']==bool(r['prediction']) and row['normalized_nonempty']==bool(norm(r['prediction']))
  if name=='formal.json':
   assert not r['gold_answers'];best=max((r['start_logits'][s]+r['end_logits'][e],-s,-e) for s in r['context_tokens'] for e in r['context_tokens'] if 0<=e-s<30)
   assert r['span']==[-best[1],-best[2]] and best[0]==r['score']
   s,e=r['span'];assert r['char_span']==[r['offsets'][s][0],r['offsets'][e][1]]
for group in ['answerable','unanswerable','balanced']:
 rows=[r for r in expected.values() if group=='balanced' or r['group']==group];v=load('results.json')[group]
 assert len(rows)==v['n']
 for m in ['exact','f1']:assert abs(v[m]-100*sum(r[m] for r in rows)/len(rows))<1e-10
for m in ['exact','f1']:assert abs(load('official_results.json')[m]-load('results.json')['unanswerable'][m])<1e-10
v=dict(status='passed',metrics_checked=256,exhaustive_spans_checked=128,human_review=False,inputs={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['formal.json','answerable_formal.json','pools.json','selected.json','protocol147.json','verify.py']});(R/'independent_audit.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
