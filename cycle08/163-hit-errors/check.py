import hashlib,json,string,re,sys,collections
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def load(n):return json.loads(Path(n).read_bytes())
def tokens(s):return re.sub(r'\b(?:a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split()
def words(s):return set(re.split('[^a-z0-9]+',s.lower()))-{''}
ids=load('selected.json')
dev={r['article'] for r in load('pools.json')['development']}
docs={};qs={}
for a in load(sys.argv[1])['data']:
 if sha(a['title'].encode()) not in dev:continue
 for p in a['paragraphs']:
  key=sha(p['context'].encode())
  if p['qas']:docs[key]=p['context']
  for q in p['qas']:qs[q['id']]=key,q
index=collections.defaultdict(set)
for k,t in docs.items():
 for w in words(t):index[w].add(k)
rows=load('formal.json');assert len(rows)==256 and load('smoke.json')==rows[:8]+rows[128:136]
counts=collections.Counter()
for i,(a,b) in enumerate(zip(rows,rows[128:])):
 key,q=qs[ids[i]]
 score=collections.Counter(dict.fromkeys(docs,0))
 for w in words(q['question']):score.update(index[w])
 order=sorted(score,key=lambda k:(-score[k],k))
 hit=order[0]==key
 counts['hits']+=hit;counts['ties']+=score[order[0]]==score[order[1]]
 counts[('hit' if hit else 'miss')+str(a['em'])+str(b['em'])]+=1
 if hit:assert a['prediction']==b['prediction']
 for r,k in [(a,key),(b,order[0])]:
  assert r['retrieval']==dict(top=order[0],rank=order.index(key)+1,overlap=score[order[0]],docs=len(docs))
  assert ids[i]==r['id'] and r['context_sha256']==k and r['gold_answers']==q['answers']
  ix=r['context_tokens']
  v,s,e=min((-(r['start_logits'][s]+r['end_logits'][e]),s,e) for e in ix for s in range(max(ix[0],e-29),e+1))
  l,h=r['offsets'][s][0],r['offsets'][e][1]
  assert [s,e]==r['span'] and -v==r['score'] and docs[k][l:h]==r['prediction']
  t=tokens(r['prediction']);g=[tokens(x['text']) for x in q['answers'] if tokens(x['text'])] or [[]]
  f=max(2*sum((collections.Counter(t)&collections.Counter(u)).values())/(len(t)+len(u)) if t or u else 1 for u in g)
  assert int(t in g)==r['em'] and abs(f-r['f1'])<1e-12
  for n in ['em','f1','tokens']:counts[r['arm']+'_'+n]+=r[n]
audit=load('ranks.json')
hits=[r for r in rows[:128] if r['retrieval']['rank']==1]
assert len(audit)==len(hits)
for r,d in zip(hits,audit):
 b=rows[128+ids.index(r['id'])]
 assert all(r[k]==b[k] for k in ['offsets','start_logits','end_logits','context_tokens','score'])
 ctx=docs[r['context_sha256']];ix=r['context_tokens'];off=r['offsets']
 gold=[(x['answer_start'],x['answer_start']+len(x['text'])) for x in r['gold_answers']]
 refs=[tokens(ctx[l:h]) for l,h in gold if tokens(ctx[l:h])] or [[]]
 pairs={};matches=[]
 for j in ix:
  for i in range(max(ix[0],j-29),j+1):
   interval=off[i][0],off[j][1]
   value=r['start_logits'][i]+r['end_logits'][j],-i,-j
   pairs[value]=interval
   if tokens(ctx[slice(*interval)]) in refs:matches.append(value)
 first=None
 if matches:
  best=max(matches);l,h=pairs[best]
  first=dict(rank=1+sum(x>best for x in pairs),gap=r['score']-best[0],offset=[l,h],text=ctx[l:h])
 aligned=bool(set(gold)&set(pairs.values()))
 shared=any(x==y for g in gold for x,y in zip(r['char_span'],g))
 assert d==dict(id=r['id'],em=r['em'],legal=len(pairs),first=first,shared=shared,aligned=aligned)
 counts['aligned']+=aligned
 if not r['em']:
  counts['shared']+=shared
  counts['error_aligned']+=aligned
  counts['all']+=bool(first)
  counts['matching_location']+=bool(first and tuple(first['offset']) in gold)
  for k in [2,5,10]:counts['oracle'+str(k)]+=bool(first and first['rank']<=k)
result=dict(data=sha(Path(sys.argv[1]).read_bytes()),formal=sha(Path('formal.json').read_bytes()),ranks=sha(Path('ranks.json').read_bytes()),argmax=256,docs=len(docs),counts=counts)
print(result)
Path('checks.json').write_text(json.dumps(result,indent=2))
