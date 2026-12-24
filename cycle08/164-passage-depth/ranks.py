"""Aggregate nested retrieval depths. Selection uses scores alone."""
from run import read,put
rows=read('formal.json')
result=[]
for i,qid in enumerate(read('selected.json')):
    group=rows[i::128]
    for k in (1,2,3):
        r=max(group[:k],key=lambda x:x['score'])
        rank=r['retrieval']['rank']
        result.append(dict(id=qid,k=k,hit=rank<=k,winner=r['arm'],em=r['em'],f1=r['f1'],rank=rank))
put('ranks.json',result)
for k in (1,2,3):
    arm=result[k-1::3]
    print(k,{f:sum(x[f] for x in arm) for f in ['hit','em','f1']})
