"""Frozen prediction scoring contrast; official scorer, no model selection."""
import json, hashlib, collections
from pathlib import Path
import official_evaluate as official
R=Path(__file__).resolve().parent
def main():
 protocol=json.loads((R/'protocol143.json').read_text());assert hashlib.sha256((R/'formal.json').read_bytes()).hexdigest()==protocol['frozen_input_sha256']
 rows=json.loads((R/'formal.json').read_text());out=[]
 for r in rows:
  pred=r['prediction'];golds=[a['text'] for a in r['gold_answers'] if official.normalize_answer(a['text'])] or ['']
  fs=[official.compute_f1(g,pred) for g in golds];idx=max(range(len(fs)),key=lambda i:fs[i]);g=golds[idx]
  pt=official.get_tokens(pred);gt=official.get_tokens(g);overlap=sum((collections.Counter(pt)&collections.Counter(gt)).values())
  out.append(dict(id=r['id'],article_sha256=r['article_sha256'],prediction=pred,best_f1_reference=g,raw_exact=int(pred in golds),em=max(official.compute_exact(g,pred) for g in golds),f1=fs[idx],precision=overlap/len(pt) if pt else 0,recall=overlap/len(gt) if gt else 0,pred_tokens=len(pt),gold_tokens=len(gt),overlap=overlap))
 partial=[x for x in out if 0<x['f1']<1]
 result=dict(n=len(out),articles=len(set(x['article_sha256'] for x in out)),raw_exact=sum(x['raw_exact'] for x in out),em_hits=sum(x['em'] for x in out),f1_percent=100*sum(x['f1'] for x in out)/len(out),gap_pp=100*sum(x['f1']-x['em'] for x in out)/len(out),normalization_rescued=sum(x['em'] and not x['raw_exact'] for x in out),partial=len(partial),zero=sum(x['f1']==0 for x in out),f1_one_em_zero=sum(x['f1']==1 and x['em']==0 for x in out),partial_precision_one=sum(x['precision']==1 for x in partial),partial_recall_one=sum(x['recall']==1 for x in partial),partial_both_below_one=sum(x['precision']<1 and x['recall']<1 for x in partial),examples=partial[:3],input_sha256=protocol['frozen_input_sha256'])
 (R/'metric_rows.json').write_text(json.dumps(out,indent=2));(R/'metric_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
