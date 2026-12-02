"""Independent arithmetic: no analyzer or official scorer imports."""
import json,re,string,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def tokens(s):
 s=''.join(ch for ch in s.lower() if ch not in string.punctuation)
 return re.sub(r'\b(a|an|the)\b',' ',s).split()
def pair(g,p):
 a,b=tokens(g),tokens(p);remaining=list(b);hit=0
 for t in a:
  if t in remaining:remaining.remove(t);hit+=1
 return int(a==b),2*hit/(len(a)+len(b)) if a and b else float(a==b),hit
rows=json.loads((R/'formal.json').read_text());got=json.loads((R/'metric_rows.json').read_text());assert len(rows)==len(got)==128
for r,x in zip(rows,got):
 assert x['id']==r['id'];vals=[pair(g['text'],r['prediction']) for g in r['gold_answers']]
 assert x['em']==max(v[0] for v in vals) and abs(x['f1']-max(v[1] for v in vals))<1e-12
 assert x['raw_exact']==int(any(g['text']==r['prediction'] for g in r['gold_answers']))
 a,b=tokens(x['best_f1_reference']),tokens(r['prediction']);hit=pair(x['best_f1_reference'],r['prediction'])[2]
 assert x['overlap']==hit and x['pred_tokens']==len(b) and x['gold_tokens']==len(a)
 assert abs(x['precision']-hit/len(b))<1e-12 and abs(x['recall']-hit/len(a))<1e-12
s=json.loads((R/'metric_results.json').read_text());assert s['raw_exact']==sum(x['raw_exact'] for x in got);assert s['em_hits']==sum(x['em'] for x in got)
assert abs(s['gap_pp']-100*sum(x['f1']-x['em'] for x in got)/128)<1e-12
assert s['partial']==sum(0<x['f1']<1 for x in got);assert s['normalization_rescued']==sum(x['em'] and not x['raw_exact'] for x in got)
result={'status':'passed','n':128,'input_sha256':hashlib.sha256((R/'formal.json').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'human_review':False}
(R/'metric_audit.json').write_text(json.dumps(result,indent=2));print(result)
