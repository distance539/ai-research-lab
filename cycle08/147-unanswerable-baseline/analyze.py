"""Official metric aggregation, no threshold search."""
import json
from pathlib import Path
from official_evaluate import compute_exact,compute_f1,normalize_answer
R=Path(__file__).resolve().parent
rows=[];results={}
for group,name in [('answerable','answerable_formal.json'),('unanswerable','formal.json')]:
 data=json.loads((R/name).read_text());out=[]
 for r in data:
  gold=[g['text'] for g in r['gold_answers'] if normalize_answer(g['text'])] or ['']
  out.append(dict(id=r['id'],group=group,raw_nonempty=bool(r['prediction']),normalized_nonempty=bool(normalize_answer(r['prediction'])),exact=max(compute_exact(g,r['prediction']) for g in gold),f1=max(compute_f1(g,r['prediction']) for g in gold)))
 rows+=out
 for label,subset in [(group,out)]:
  results[label]=dict(n=len(subset),articles=len({r['article_sha256'] for r in data}),raw_nonempty=sum(r['raw_nonempty'] for r in subset),normalized_nonempty=sum(r['normalized_nonempty'] for r in subset),exact=100*sum(r['exact'] for r in subset)/len(subset),f1=100*sum(r['f1'] for r in subset)/len(subset))
results['balanced']=dict(n=len(rows),exact=100*sum(r['exact'] for r in rows)/len(rows),f1=100*sum(r['f1'] for r in rows)/len(rows))
(R/'metric_rows.json').write_text(json.dumps(rows,indent=2));(R/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
