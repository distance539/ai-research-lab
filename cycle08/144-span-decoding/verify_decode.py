"""Independent exhaustive Cartesian audit, imports neither decoder nor official scorer."""
import json,hashlib,itertools
from pathlib import Path
from audit import norm,f1
R=Path(__file__).resolve().parent
rows=json.loads((R/'formal.json').read_text());out=json.loads((R/'decode_rows.json').read_text());assert len(rows)==len(out)==128
for r,v in zip(rows,out):
 assert r['id']==v['id']
 for name,p in v['policies'].items():
  ix=list(range(len(r['start_logits']))) if name=='independent_all' else r['context_tokens']
  best=None
  for s,e in itertools.product(ix,repeat=2):
   if name=='ordered_context' and s>e:continue
   if name=='bounded_context_30' and not 0<=e-s<30:continue
   item=(r['start_logits'][s]+r['end_logits'][e],-s,-e)
   if best is None or item>best:best=item
  s,e=p['span'];valid=s in r['context_tokens'] and e in r['context_tokens'] and s<=e
  assert p['valid_context_interval']==valid and p['legal30']==(valid and e-s<30)
  assert p['span']==[-best[1],-best[2]] and abs(p['score']-best[0])<1e-12
  assert p['exact']==max(int(norm(g['text'])==norm(p['prediction'])) for g in r['gold_answers'])
  assert abs(p['f1']-max(f1(g['text'],p['prediction']) for g in r['gold_answers']))<1e-12
summary=json.loads((R/'decode_results.json').read_text())
for name,v in summary.items():
 assert v['invalid']==sum(not x['policies'][name]['valid_context_interval'] for x in out)
 assert v['illegal30']==sum(not x['policies'][name]['legal30'] for x in out)
 assert v['changed']==sum(x['policies'][name]['span']!=x['policies']['bounded_context_30']['span'] for x in out)
 for key,field in [('EM','exact'),('F1','f1')]:assert abs(v[key]-100*sum(x['policies'][name][field] for x in out)/128)<1e-10
result=dict(status='passed',comparisons=512,input_sha256=hashlib.sha256((R/'formal.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),human_review=False)
(R/'decode_audit.json').write_text(json.dumps(result,indent=2));print(result)
