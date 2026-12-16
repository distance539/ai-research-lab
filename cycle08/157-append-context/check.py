"""Independent end-first audit using only the standard library."""
import argparse,json,hashlib,pathlib
P=pathlib.Path
load=lambda n:json.loads(P(n).read_text())
sha=lambda n:hashlib.sha256(P(n).read_bytes()).hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--data',default='dev-v2.0.json')
f=p.parse_args().data
assert sha(f)=='80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'
ids=[v['id'] for v in load('pools.json')['development'] if v['answerable']][:128]
rows=load('rows.json')
assert ids==load('selected.json')==list(rows)
src={q['id']:(a['title'],b['context']) for a in load(f)['data'] for b in a['paragraphs'] for q in b['qas'] if q['id'] in rows}
diff=local=donor=overlap=0
for i,k in enumerate(ids):
    r=rows[k]
    d=r['donor']
    assert d==next(ids[j%128] for j in range(i+1,i+128) if src[ids[j%128]][0]!=src[k][0])
    wins=[]
    for mode,names in [('base','a'),('joint','ab')]:
        z=r[mode]
        assert len(z['start'])==len(z['end'])==384
        start=len(r['q'])
        for name in names:
            seg=r[name]
            size=len(seg['offset'])
            assert size==len(seg['ids'])==min(seg['full'],256 if name=='a' else 96)
            stop=start+size
            assert stop<384
            neg,a,b=min((-(z['end'][j]+z['start'][u]),u,j) for j in range(start,stop) for u in range(max(start,j-29),j+1))
            x,y=seg['offset'][a-start][0],seg['offset'][b-start][1]
            t=src[k if name=='a' else d][1][x:y]
            w=z[name]
            assert (w['tokens'],w['chars'],w['text'],w['raw'])==([a,b],[x,y],t,-neg)
            wins.append((-neg,t,a,b))
            start=stop
    old,new,extra=wins
    take=extra[0]>new[0]
    assert r['winner']=='ab'[take]
    donor+=take
    diff+=old[1]!=(extra if take else new)[1]
    if old[1]!=new[1]:
        local+=1
        overlap+=max(old[2],new[2])<=min(old[3],new[3])
assert load('summary.json')==dict(changed=diff,restricted=local,donor=donor)
out=dict(spans=len(ids)*3,changed=diff,restricted=local,donor=donor,overlap=overlap,
         clipped=sum(x['a']['full']>256 for x in rows.values()),added=sum(len(x['b']['ids']) for x in rows.values()),
         inputs={n:sha(n) for n in ['rows.json','pools.json','selected.json','summary.json','check.py']},data=sha(f))
P('checks.json').write_text(json.dumps(out,indent=2))
print(out)
