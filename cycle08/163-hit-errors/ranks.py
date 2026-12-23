"""Frozen span oracle, run after formal inference."""
import json,sys
from pathlib import Path
from official_evaluate import normalize_answer
def load(p):return json.loads(Path(p).read_bytes())
selected=set(load('selected.json'))
contexts={q['id']:p['context'] for a in load(sys.argv[1])['data'] for p in a['paragraphs'] for q in p['qas'] if q['id'] in selected}
out=[]
for r in load('formal.json')[:128]:
 if r['retrieval']['rank']!=1:continue
 ix=r['context_tokens'];off=r['offsets'];ctx=contexts[r['id']]
 refs={normalize_answer(g['text']) for g in r['gold_answers']}-{''} or {''}
 gold={(g['answer_start'],g['answer_start']+len(g['text'])) for g in r['gold_answers']}
 spans=sorted((-(r['start_logits'][i]+r['end_logits'][j]),i,j) for i in ix for j in ix if i<=j<i+30)
 first=None;aligned=False
 for rank,(v,i,j) in enumerate(spans,1):
  lo,hi=off[i][0],off[j][1]
  aligned |= (lo,hi) in gold
  if first is None and normalize_answer(ctx[lo:hi]) in refs:
   first=dict(rank=rank,text=ctx[lo:hi],offset=[lo,hi],gap=r['score']+v)
 out.append(dict(id=r['id'],em=r['em'],legal=len(spans),aligned=aligned,first=first,
                 shared=any(l==r['char_span'][0] or h==r['char_span'][1] for l,h in gold)))
Path('ranks.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
print('hits',len(out))
