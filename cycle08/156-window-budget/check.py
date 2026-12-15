"""Independent standard-library replay. Run without -O."""
import argparse,hashlib,json,re,string,collections
from pathlib import Path

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def words(s):
    plain=s.lower().translate(str.maketrans('','',string.punctuation))
    return re.sub(r'\b(?:a|an|the)\b',' ',plain).split()

def fscore(a,b):
    both=sum((collections.Counter(a)&collections.Counter(b)).values())
    return 2*both/(len(a)+len(b)) if a or b else 1

def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--data',default='dev-v2.0.json')
    path=cli.parse_args().data
    assert digest(path)=='80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'
    ids=load('selected.json')
    rows=load('rows.json')
    assert list(rows)==ids and len(ids)==128
    assert ids==[r['id'] for r in load('pools.json')['development'] if r['answerable']][:128]
    src={q['id']:(p['context'],q['answers']) for a in load(path)['data']
         for p in a['paragraphs'] for q in p['qas'] if q['id'] in rows}
    out=load('summary.json')
    audit=collections.Counter()
    for mode,widths in [('long',[326]),('split',[160,186])]:
        ems=[]; scores=[]; visible=total=0
        mac=sum(12*(4*l*384**2+2*l*384*1536+2*l*l*384) for l in widths)
        for k,r in rows.items():
            text,gold=src[k]
            refs=[words(g['text']) for g in gold if words(g['text'])] or [[]]
            choices=[]; seen=False; shared=[]
            for w,(s,l) in enumerate(zip(r[mode],widths,strict=True)):
                audit['slots']+=1
                assert l==len(s['start'])==len(s['end'])==s['width']
                assert s['window']==w
                q=r['question']
                assert s['input_ids'][:len(q)+2]==[101]+q+[102] and s['input_ids'][-1]==102
                total+=len(s['input_ids'])
                mask=[i for i,(a,b) in enumerate(s['offsets']) if b>a]
                assert mask==s['context_tokens']==list(range(len(q)+2,len(s['input_ids'])-1))
                shared.extend((s['input_ids'][i],s['offsets'][i]) for i in mask)
                if not mask:
                    assert 'winner' not in s
                    continue
                lo=s['offsets'][mask[0]][0]; hi=s['offsets'][mask[-1]][1]
                seen |= any(lo<=g['answer_start'] and g['answer_start']+len(g['text'])<=hi for g in gold)
                neg,i,j=min((-(s['end'][j]+s['start'][i]),i,j) for j in mask for i in range(max(mask[0],j-29),j+1))
                a,b=s['offsets'][i][0],s['offsets'][j][1]
                cls=s['start'][0]+s['end'][0]
                assert s['winner']==dict(raw=-neg,window=w,text=text[a:b],chars=[a,b],tokens=[i,j],cls=cls,margin=-neg-cls)
                choices.append((neg,w,text[a:b]))
                audit['winners']+=1
            base=r['long'][0]
            assert shared==[(base['input_ids'][i],base['offsets'][i]) for i in base['context_tokens']]
            assert len(shared)==r['prefix']==min(r['length'],323-len(q),340-2*len(q))
            _,w,t=min(choices)
            em=int(words(t) in refs)
            f=max(fscore(words(t),ref) for ref in refs)
            v=r[mode+'_answer']
            assert (v['window'],v['text'],v['em'],v['visible'])==(w,t,em,seen) and abs(v['f1']-f)<1e-12
            audit['answers']+=1
            visible+=seen;ems.append(em);scores.append(f)
            if mode=='split':
                a=r['long_answer']
                audit['changed_to_second']+=int(t!=a['text'] and w==1)
                audit['selected_second']+=w
                audit['lost_first_correct']+=int(a['em']>em and words(choices[0][2]) in refs)
                audit['prefix_tokens']+=len(shared)
        assert abs(out[mode]['F1']-sum(scores)*100/128)<1e-9
        assert [out[mode][k] for k in ('mac','correct','tokens','visible')]==[mac,sum(ems),total,visible]
    assert out['long']['mac']==out['split']['mac']
    diff=[r['long_answer']['em']-r['split_answer']['em'] for r in rows.values()]
    assert (out['long_only'],out['split_only'])==(diff.count(1),diff.count(-1))
    assert out['cut']==sum(r['prefix']<r['length'] for r in rows.values())
    assert out['second']==sum('winner' in r['split'][1] for r in rows.values())
    assert out['changed']==sum(r['long_answer']['text']!=r['split_answer']['text'] for r in rows.values())
    hashes={p:digest(p) for p in ['budget.py','run.py','check.py','rows.json','summary.json','protocol.json','resources.json','selected.json','pools.json','official_evaluate.py']}
    hashes['dev-v2.0.json']=digest(path)
    Path('checks.json').write_text(json.dumps(dict(audit=audit,sha256=hashes),indent=2))
    print(audit)
if __name__=='__main__':main()
