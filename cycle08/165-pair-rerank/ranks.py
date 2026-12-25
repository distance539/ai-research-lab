"""Stable reranking inside the frozen lexical shortlist."""
from run import read,put,register
import sys,re
from pathlib import Path
def pairs(text):
    w=re.findall('[a-z0-9]+',text.lower())
    return set(zip(w,w[1:]))
allrows=register(Path(sys.argv[1]))
docs={r['context_sha256']:pairs(allrows[r['id']][1]['context']) for r in read('pools.json')['development']}
rows=read('formal.json')
result=[]
for i,qid in enumerate(read('selected.json')):
    q=pairs(allrows[qid][2]['question'])
    group=rows[i::128]
    scores=[len(q & docs[r['context_sha256']]) for r in group]
    order=sorted([1,2,3],key=lambda j:-scores[j-1])
    old=group[0]['retrieval']['rank']
    new=order.index(old)+1 if old<=3 else old
    chosen=[group[0],group[order[0]-1]]
    result.append(dict(id=qid,pairs=scores,order=order,rank=[old,new],
        em=[r['em'] for r in chosen],f1=[r['f1'] for r in chosen]))
put('ranks.json',result)
for j in range(2):
    print(j,sum(x['rank'][j]==1 for x in result),sum(x['em'][j] for x in result),sum(x['f1'][j] for x in result))
