"""Independent stdlib recount; does not import experimental implementation."""
import json,hashlib,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
read=lambda n:json.loads((P/n).read_text())
f=read('overlap_features.json');s=read('overlap_summary.json');z=read('overlap_logits.json');ids=read('selected.json');base={r['id']:r for r in read('formal.json')};checks=0
for k,rows in f.items():
 assert set(r['id'] for r in rows)==set(ids);checks+=1
 counts=[len(r['input_ids']) for r in rows];padded=sum(max(counts[i:i+8])*len(counts[i:i+8]) for i in range(0,len(counts),8))
 visible=set();refs=set()
 for j,r in enumerate(rows):
  ix=r['context_tokens'];off=r['offsets'];g=r['gold_answers'];assert g==base[r['id']]['gold_answers'];assert r['context_sha256']==base[r['id']]['context_sha256'];checks+=2
  assert len(z[k][j]['start'])==max(counts[j//8*8:j//8*8+8]);assert len(z[k][j]['end'])==len(z[k][j]['start']);checks+=2
  if r['window']==0:
   old=base[r['id']];assert [off[t] for t in ix]==[old['offsets'][t] for t in old['context_tokens']];checks+=1
  else:
   prev=rows[j-1];assert prev['id']==r['id'];a=[prev['offsets'][t] for t in prev['context_tokens']];b=[off[t] for t in ix];n=int(k);assert not n or a[-n:]==b[:n];checks+=1
  for gi,answer in enumerate(g):
   if off[ix[0]][0]<=answer['answer_start'] and answer['answer_start']+len(answer['text'])<=off[ix[-1]][1]:visible.add(r['id']);refs.add((r['id'],gi))
 v=s[k];assert [len(rows),sum(counts),padded,len(visible),len(refs)]==[v[t] for t in ['features','input_tokens','padded_tokens','visible_questions','visible_references']];checks+=5
 assert statistics.median(v['forward_seconds'])==v['median_seconds'];checks+=1
out={'status':'passed','checks':checks,'human_review':False,'sha256':{n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['overlap_features.json','overlap_logits.json','overlap_summary.json','selected.json','formal.json','check_overlap.py']}}
(P/'overlap_check.json').write_text(json.dumps(out,indent=2));print(out)
