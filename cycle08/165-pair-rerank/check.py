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
rows=load('formal.json');assert len(rows)==384 and load('smoke.json')==sum([rows[j:j+8] for j in (0,128,256)],[])
counts=collections.Counter()
out=load('ranks.json')
assert len(out)==128
for i in range(128):
 key,q=qs[ids[i]]
 score=collections.Counter(dict.fromkeys(docs,0))
 for w in words(q['question']):score.update(index[w])
 order=sorted(score,key=lambda k:(-score[k],k))
 group=rows[i::128]
 best=None
 rank=order.index(key)+1
 for depth,(r,k) in enumerate(zip(group,order),1):
  assert r['arm']==depth
  assert r['retrieval']==dict(top=order[:3],rank=order.index(key)+1,overlap=score[order[0]],docs=len(docs))
  assert ids[i]==r['id'] and r['context_sha256']==k and r['gold_answers']==q['answers']
  ix=r['context_tokens']
  v,s,e=min((-(r['start_logits'][s]+r['end_logits'][e]),s,e) for e in ix for s in range(max(ix[0],e-29),e+1))
  l,h=r['offsets'][s][0],r['offsets'][e][1]
  assert [s,e]==r['span'] and -v==r['score'] and docs[k][l:h]==r['prediction']
  t=tokens(r['prediction']);g=[tokens(x['text']) for x in q['answers'] if tokens(x['text'])] or [[]]
  f=max(2*sum((collections.Counter(t)&collections.Counter(u)).values())/(len(t)+len(u)) if t or u else 1 for u in g)
  assert int(t in g)==r['em'] and abs(f-r['f1'])<1e-12
 def bigrams(text):
  seq=re.sub('[^a-z0-9]+',' ',text.lower()).split()
  return {' '.join(seq[j:j+2]) for j in range(len(seq)-1)}
 b=bigrams(q['question'])
 values=[sum(t in bigrams(docs[k]) for t in b) for k in order[:3]]
 perm=[j for _,j in sorted((-v,j) for j,v in enumerate(values,1))]
 reordered=[order[j-1] for j in perm]+order[3:]
 new=reordered.index(key)+1
 chosen=[group[0],group[perm[0]-1]]
 em=[x['em'] for x in chosen]
 assert out[i]==dict(id=ids[i],pairs=values,order=perm,rank=[rank,new],em=em,f1=[x['f1'] for x in chosen])
 for j,pos in enumerate((rank,new)):
  for field in ('em','f1','tokens'):counts[field+str(j)]+=chosen[j][field]
  counts['hit'+str(j)]+=int(pos==1)
  counts['rr'+str(j)]+=1/pos if pos<=3 else 0
 counts['pool']+=int(rank<=3)
 counts['changed']+=int(perm[0]!=1)
 counts['tie']+=int(values.count(max(values))>1)
 counts['up']+=int(new<rank)
 counts['down']+=int(new>rank)
 counts['hit%d%d_em%d%d'%(rank==1,new==1,*em)]+=1
result=dict(data=sha(Path(sys.argv[1]).read_bytes()),formal=sha(Path('formal.json').read_bytes()),ranks=sha(Path('ranks.json').read_bytes()),argmax=len(rows),docs=len(docs),counts=counts)
print(result)
Path('checks.json').write_text(json.dumps(result,indent=2))
