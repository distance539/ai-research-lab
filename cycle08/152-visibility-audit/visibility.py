"""Deterministic audit of frozen real model offsets; no new semantic labels."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text())
def main():
 rows=read('formal.json');scores={r['id']:r for r in read('scores.json')};out=[]
 for r in rows:
  ix=r['context_tokens'];off=r['offsets'];left=off[ix[0]][0];right=off[ix[-1]][1];gold=[]
  for g in r['gold_answers']:
   a=g['answer_start'];b=a+len(g['text']);visible=left<=a and b<=right
   spans=[(s,e) for s in ix for e in ix if s<=e<s+30 and off[s][0]==a and off[e][1]==b]
   gold.append(dict(start=a,end=b,visible=visible,exact_span=bool(spans)))
  v=any(g['visible'] for g in gold);legal=any(g['exact_span'] for g in gold)
  assert v==r['gold_visible']
  out.append(dict(id=r['id'],article=r['article_sha256'],visible_left=left,visible_right=right,context_tokens=len(ix),gold=gold,visible=v,exact_span=legal,exact=scores[r['id']]['exact'],f1=scores[r['id']]['f1']))
 summary={'n':len(out),'references':sum(len(r['gold']) for r in out),'visible_references':sum(g['visible'] for r in out for g in r['gold']),'exact_span_references':sum(g['exact_span'] for r in out for g in r['gold']),'question_truncated':sum(r['question_truncated'] for r in rows),'context_tokens_min':min(r['context_tokens'] for r in out),'context_tokens_max':max(r['context_tokens'] for r in out),'strata':{}}
 for name,group in [('visible',[r for r in out if r['visible']]),('invisible',[r for r in out if not r['visible']]),('exact_span',[r for r in out if r['exact_span']]),('visible_no_exact_span',[r for r in out if r['visible'] and not r['exact_span']])]:
  summary['strata'][name]={'n':len(group),'hits':sum(r['exact'] for r in group),'em':100*sum(r['exact'] for r in group)/len(group) if group else None}
 for n,v in [('visibility_rows.json',out),('visibility_summary.json',summary)]: (R/n).write_text(json.dumps(v,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
