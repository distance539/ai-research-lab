"""Independent teaching threshold selection; protocol frozen before inference."""
import json,hashlib
from pathlib import Path
from official_evaluate import compute_exact,compute_f1
R=Path(__file__).resolve().parent
def load(n):return json.loads((R/n).read_text())
def rows(names):
 out=[]
 for n in names:
  for r in load(n):
   gold=[a['text'] for a in r['gold_answers']] or [''];out.append(dict(id=r['id'],article=r['article_sha256'],answerable=bool(r['gold_answers']),margin=r['start_logits'][0]+r['end_logits'][0]-r['score'],em=max(compute_exact(g,r['prediction']) for g in gold),f1=max(compute_f1(g,r['prediction']) for g in gold)))
 return out
def evaluate(rs,t):
 return dict(n=len(rs),em=100*sum((not r['answerable']) if r['margin']>t else r['em'] for r in rs)/len(rs),f1=100*sum((not r['answerable']) if r['margin']>t else r['f1'] for r in rs)/len(rs),false_reject=sum(r['answerable'] and r['margin']>t for r in rs),false_answer=sum(not r['answerable'] and r['margin']<=t for r in rs))
def fit(rs):
 ts=[min(r['margin'] for r in rs)-1]+sorted({r['margin'] for r in rs});curve=[dict(threshold=t,**evaluate(rs,t)) for t in ts];return max(curve,key=lambda x:(x['em'],-x['threshold'])),curve
s=rows(['formal.json']);d=rows(['development_answerable.json','development_unanswerable.json']);assert not {r['article'] for r in s}&{r['article'] for r in d};best,curve=fit(s);diag,dc=fit(d)
out=dict(selection_fit=best,development_fit_diagnostic=diag,selection_threshold_on_development=evaluate(d,best['threshold']),zero_on_selection=evaluate(s,0),zero_on_development=evaluate(d,0),development_threshold_on_selection=evaluate(s,diag['threshold']),selection_articles=len({r['article'] for r in s}),development_articles=len({r['article'] for r in d}),confirmation_used=False)
for n,v in [('threshold_rows.json',dict(selection=s,development=d)),('threshold_curve.json',dict(selection=curve,development=dc)),('threshold_results.json',out)]: (R/n).write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps(out,indent=2))
