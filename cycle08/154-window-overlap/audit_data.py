"""Independent original-data identity/span audit, explicitly supplied local public data."""
import json,hashlib,sys
from pathlib import Path
R=Path(__file__).resolve().parent;p=Path(sys.argv[1]);lock=json.loads((R/'resources.json').read_text());sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==next(i['sha256'] for i in lock['files'] if i['name']=='dev-v2.0.json')
selected=set(json.loads((R/'selected.json').read_text()));source={q['id']:(a['title'],par['context'],q['answers']) for a in json.loads(p.read_text())['data'] for par in a['paragraphs'] for q in par['qas'] if q['id'] in selected}
for r in json.loads((R/'formal.json').read_text()):
 title,c,g=source[r['id']];assert hashlib.sha256(c.encode()).hexdigest()==r['context_sha256'];assert hashlib.sha256(title.encode()).hexdigest()==r['article_sha256'];assert r['gold_answers']==g
 lo,hi=r['char_span'];assert c[lo:hi]==r['prediction'];offset=r['offsets'];positions=r['context_tokens'];visible=any(any(offset[t][0]<=x['answer_start']<offset[t][1] for t in positions) and any(offset[t][0]<x['answer_start']+len(x['text'])<=offset[t][1] for t in positions) for x in g);assert visible==r['gold_visible']
result=dict(status='passed',n=len(source),dataset_sha256=sha,prediction_slice_exact=True,labels_exact=True,visibility_exact=True,human_review=False)
(R/'audit_data_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
