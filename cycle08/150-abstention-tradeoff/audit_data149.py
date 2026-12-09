import json,sys,hashlib,unicodedata
from pathlib import Path
R=Path(__file__).resolve().parent;data=Path(sys.argv[1]);sha=lambda b:hashlib.sha256(b).hexdigest();assert sha(data.read_bytes())=='80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'
allrows={q['id']:(a['title'],p['context'],q) for a in json.loads(data.read_text())['data'] for p in a['paragraphs'] for q in p['qas']};checks=0
for name in ['formal.json','development_answerable.json','development_unanswerable.json']:
 for r in json.loads((R/name).read_text()):
  title,ctx,q=allrows[r['id']];assert sha(title.encode())==r['article_sha256'];assert sha(ctx.encode())==r['context_sha256'];assert r['gold_answers']==q['answers'];lo,hi=r['char_span'];assert ctx[lo:hi]==r['prediction'];checks+=1
pools=json.loads((R/'pools.json').read_text())
for field in ['id','article','normalized_context_sha256']:
 sets=[{r[field] for r in rows} for rows in pools.values()];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
out=dict(status='passed',rows=checks,data_sha256=sha(data.read_bytes()),pool_disjoint=True,confirmation_predictions_read=False);(R/'data_audit149.json').write_text(json.dumps(out,indent=2));print(out)
