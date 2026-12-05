"""Independent decoding and metric audit; no import of run.py or official evaluator."""
import json,re,string,collections,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def norm(s):return re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split()
def f1(a,b):
 a,b=norm(a),norm(b);v=sum((collections.Counter(a)&collections.Counter(b)).values());return 2*v/(len(a)+len(b)) if a and b else float(a==b)
def main():
 rows=json.loads((R/'formal.json').read_text());scores=[]
 for r in rows:
  best=None
  for j in r['context_tokens']:
   for k in range(j,min(j+30,len(r['end_logits']))):
    if k not in r['context_tokens']:continue
    v=(r['start_logits'][j]+r['end_logits'][k],-j,-k)
    if best is None or v>best:best=v
  assert r['span']==[-best[1],-best[2]] and abs(best[0]-r['score'])<1e-12
  s,e=r['span'];assert r['char_span']==[r['offsets'][s][0],r['offsets'][e][1]]
  scores.append(dict(id=r['id'],exact=max(int(norm(g['text'])==norm(r['prediction'])) for g in r['gold_answers']),f1=max(f1(g['text'],r['prediction']) for g in r['gold_answers']),gold_visible=r['gold_visible']))
 off=json.loads((R/'official_results.json').read_text());assert len(scores)==128 and abs(off['exact']-100*sum(x['exact'] for x in scores)/128)<1e-10 and abs(off['f1']-100*sum(x['f1'] for x in scores)/128)<1e-10
 summary=dict(n=128,exact_hits=sum(x['exact'] for x in scores),f1_mean=sum(x['f1'] for x in scores)/128,gold_visible=sum(x['gold_visible'] for x in scores),visible_errors=sum(not x['exact'] and x['gold_visible'] for x in scores),invisible_errors=sum(not x['exact'] and not x['gold_visible'] for x in scores),partial=sum(0<x['f1']<1 for x in scores),zero_overlap=sum(x['f1']==0 for x in scores),status='passed',input_sha256=hashlib.sha256((R/'formal.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),human_review=False)
 (R/'scores.json').write_text(json.dumps(scores,indent=2));(R/'audit_result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
