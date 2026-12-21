import sys,json,hashlib,re,collections
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def read(n):return json.loads(Path(n).read_bytes())
raw=Path(sys.argv[1]).read_bytes()
assert sha(raw)==next(f['sha256'] for f in read('resources.json')['files'] if f['name']=='dev-v2.0.json')
ids=read('selected.json')
src={q['id']:(p['context'],q['answers']) for a in json.loads(raw)['data'] for p in a['paragraphs'] for q in p['qas'] if q['id'] in ids}
rows=read('formal.json')
assert len(rows)==256 and read('smoke.json')==rows[:8]+rows[128:136]
counts=collections.Counter()
for i,key in enumerate(ids):
 c,g=src[key];l=g[0]['answer_start'];t=g[0]['text']
 assert c[l:l+len(t)]==t
 d=''.join(ch for j,ch in enumerate(c) if not l<=j<l+len(t))
 a,b=rows[i],rows[i+128]
 for r,x,arm in [(a,c,'original'),(b,d,'deleted')]:
  assert (r['id'],r['arm'],r['context_sha256'],r['gold_answers'])==(key,arm,sha(x.encode()),g)
  matches=[bool(re.search(re.escape(z['text']),x)) for z in g]
  assert matches[0]==r['first'] and any(matches)==r['any_ref']
  ix=r['context_tokens'];off=r['offsets']
  assert len(ix)==r['tokens'] and ix==list(range(ix[0],ix[-1]+1))
  v,s,e=min((-(r['start_logits'][s]+r['end_logits'][e]),s,e) for e in ix for s in range(max(ix[0],e-29),e+1))
  u,w=off[s][0],off[e][1]
  assert (r['score'],r['span'],r['char_span'],r['prediction'])==(-v,[s,e],[u,w],x[u:w])
  counts[arm+'_tokens']+=len(ix)
  counts[arm+'_candidates']+=sum(min(30,j+1) for j in range(len(ix)))
 group='first' if b['first'] else 'other' if b['any_ref'] else 'none'
 counts[group]+=1
 counts[group+'_change']+=a['prediction']!=b['prediction']
 counts['change']+=a['prediction']!=b['prediction']
 counts['any_ref']+=b['any_ref']
 counts['old_prediction_absent']+=a['prediction'] not in d
 counts['new_exact_old_ref']+=b['prediction'] in [z['text'] for z in g]
 counts['first_in_window']+=l+len(t)<=a['offsets'][a['context_tokens'][-1]][1]
assert counts['any_ref']==sum(x['any_ref'] for x in rows[128:])
assert counts['change']==sum(x['prediction']!=y['prediction'] for x,y in zip(rows,rows[128:]))
out=dict(inputs={n:sha(Path(n).read_bytes()) for n in ['formal.json','smoke.json','selected.json','check.py','run.py','config.json']},data=sha(raw),argmax=256,counts=counts)
Path('checks.json').write_text(json.dumps(out,indent=2))
print(dict(counts))
