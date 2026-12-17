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
counts={m:dict(flips=0,donor=0) for m in ['low','high']}
both=0
for k,r in rows.items():
    scores={j:sum(t in rows[j]['a']['ids'][:96] for t in set(r['q'][1:-1]))
            for j in ids if src[j][0]!=src[k][0] and len(rows[j]['a']['ids'])>=96}
    assert scores==r['scores']
    flags=[]
    for m in ['base','low','high']:
        pos=len(r['q'])
        z=r[m]
        assert len(z['start'])==len(z['end'])==384
        options=[]
        for name in (['a'] if m=='base' else ['a',m+'_seg']):
            seg=r[name]
            j=k if name=='a' else next(j for j in ids if j in scores and scores[j]==(min if m=='low' else max)(scores.values()))
            n=min(rows[j]['a']['full'],256) if name=='a' else 96
            assert seg['source']==j and len(seg['ids'])==n and pos+n<384
            for field in ['ids','offset']:assert seg[field]==rows[j]['a'][field][:n]
            neg,u,v=min((-(z['end'][v]+z['start'][u]),u,v) for v in range(pos,pos+n) for u in range(max(pos,v-29),v+1))
            a,b=seg['offset'][u-pos][0],seg['offset'][v-pos][1]
            t=src[j][1][a:b]
            w=z[name]
            assert (w['raw'],w['tokens'],w['chars'],w['text'])==(-neg,[u,v],[a,b],t)
            options.append((neg,u,name,t))
            pos+=n
        _,_,winner,t=min(options)
        if m=='base':base=t
        else:
            assert winner==z['winner'] and z['flip']==(t!=base)
            flags.append(t!=base)
            counts[m]['flips']+=t!=base
            counts[m]['donor']+=winner!='a'
    both+=all(flags)
counts.update(both=both,delta=(counts['high']['flips']-counts['low']['flips'])/len(ids))
assert counts==load('summary.json')
out=dict(counts=counts,spans=5*len(ids),data=sha(f),inputs={n:sha(n) for n in ['check.py','rows.json','summary.json','pools.json','selected.json','protocol.json','append.py']})
P('checks.json').write_text(json.dumps(out,indent=2))
print(out)
