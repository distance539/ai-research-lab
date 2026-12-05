"""Independent arithmetic audit: does not import analysis or official scorer."""
import json,re,string,hashlib,collections
from pathlib import Path
R=Path(__file__).resolve().parent
def norm(t):return re.sub(r'\b(a|an|the)\b',' ',t.lower().translate(str.maketrans('','',string.punctuation))).split()
raw=json.loads((R/'formal.json').read_text()); rows=json.loads((R/'slice_rows.json').read_text()); out=json.loads((R/'slice_results.json').read_text())
assert len(raw)==len(rows)==128
for a,b in zip(raw,rows):
 assert a['id']==b['id'];gs=[norm(g['text']) for g in a['gold_answers'] if norm(g['text'])];p=norm(a['prediction'])
 em=int(p in gs);f=max(2*sum((collections.Counter(p)&collections.Counter(g)).values())/(len(p)+len(g)) if p and g else float(p==g) for g in gs)
 assert em==b['EM'] and abs(f-b['F1'])<1e-12
 l=min(map(len,gs));n=len(a['context_tokens']);assert l==b['gold_length'] and n==b['context_length']
 assert b['answer_bin']==('1' if l==1 else '2-3' if l<4 else '4+')
 assert b['input_bin']==('<=128' if n<129 else '129-256' if n<257 else '257+')
 assert b['article']==a['article_sha256'] and b['partial']==int(not em and f>0) and b['zero']==int(f==0)
checks=0
for k,groups in out['slices'].items():
 assert sum(v['n'] for v in groups.values())==128
 for label,v in groups.items():
  chosen=[r for r in rows if r[k]==label];assert len(chosen)==v['n']
  for m in ['EM','F1']:assert abs(sum(r[m] for r in chosen)*100/len(chosen)-v[m])<1e-10;checks+=1
  for m in ['partial','zero']:assert sum(r[m] for r in chosen)==v[m];checks+=1
  assert sum(1-r['EM'] for r in chosen)==v['errors'];checks+=1
 assert sum(v['errors'] for v in groups.values())==21
 assert abs(sum(v['EM']*v['n'] for v in groups.values())/128-out['overall']['EM'])<1e-10
assert abs(sum(v['EM'] for v in out['slices']['article'].values())/len(out['slices']['article'])-out['article_macro_EM'])<1e-10
x=dict(status='passed',rows=128,aggregate_checks=checks,human_review=False,inputs={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['formal.json','slice_rows.json','slice_results.json','protocol146.json']},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(R/'slice_audit.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
