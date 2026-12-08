"""Independent brute force scores, decoder, pool membership and cutoff search."""
import json,hashlib,re,string,collections
from pathlib import Path
R=Path(__file__).resolve().parent
L=lambda n:json.loads((R/n).read_text())
def norm(s):return re.sub(r'\b(a|an|the)\b',' ',' '.join(''.join(c for c in s.lower() if c not in string.punctuation).split())).split()
def score(g,p):
 a,b=norm(g),norm(p);k=sum((collections.Counter(a)&collections.Counter(b)).values());return (a==b,(2*k/(len(a)+len(b)) if a and b else float(a==b)))
checks=0;pool=L('pools.json');sel=L('selected.json');expected=sum(([x['id'] for x in pool['selection'] if x['answerable']==v][:64] for v in [True,False]),[]);assert sel==expected
for key,names in [('selection',['formal.json']),('development',['development_answerable.json','development_unanswerable.json'])]:
 original=sum((L(n) for n in names),[]);derived=L('threshold_rows.json')[key];assert len(original)==len(derived)
 for r,v in zip(original,derived):
  ix=r['context_tokens'];candidates=[(r['start_logits'][s]+r['end_logits'][e],s,e) for s in ix for e in ix if 0<=e-s<30];z=sorted(candidates,key=lambda t:(-t[0],t[1],t[2]))[0];assert list(z[1:])==r['span'];assert z[0]==r['score'];assert v['margin']==r['start_logits'][0]+r['end_logits'][0]-z[0]
  scores=[score(g['text'],r['prediction']) for g in r['gold_answers']] or [score('',r['prediction'])];assert v['em']==max(t[0] for t in scores);assert abs(v['f1']-max(t[1] for t in scores))<1e-12;checks+=1
 margins=sorted(set(x['margin'] for x in derived));ts=[margins[0]-1]+margins
 curve=L('threshold_curve.json')[key];assert [x['threshold'] for x in curve]==ts
 for t,row in zip(ts,curve):
  correct=sum((not r['answerable']) if r['margin']>t else r['em'] for r in derived);assert row['em']==100*correct/len(derived);checks+=1
 chosen=sorted(curve,key=lambda x:(-x['em'],x['threshold']))[0];reported=L('threshold_results.json')['selection_fit' if key=='selection' else 'development_fit_diagnostic'];assert chosen==reported
ident={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in ['pools.json','selected.json','protocol149.json','formal.json','development_answerable.json','development_unanswerable.json','threshold_results.json']}
out=dict(status='passed',checks=checks,input_sha256=ident,semantic_review=False);(R/'threshold_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
