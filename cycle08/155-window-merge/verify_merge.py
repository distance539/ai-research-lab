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
    rows=load('merged.json')
    assert list(rows)==ids and len(rows)==128
    src={q['id']:(p['context'],q['answers']) for a in load(path)['data']
         for p in a['paragraphs'] for q in p['qas'] if q['id'] in rows}
    allbest=collections.defaultdict(list)
    for f,z in zip(load('overlap_features.json')['128'],load('overlap_logits.json')['128'],strict=True):
        k=f['id']
        text,gold=src[k]
        assert gold==f['gold_answers'] and hashlib.sha256(text.encode()).hexdigest()==f['context_sha256']
        mask=[n for n,(t,(l,r)) in enumerate(zip(f['token_type_ids'],f['offsets'])) if t and r>l]
        assert mask==f['context_tokens']
        # End-major enumeration, explicit lexicographic ties
        val,i,j=min((-(z['end'][j]+z['start'][i]),i,j) for j in mask for i in mask if 0<=j-i<30)
        a,b=f['offsets'][i][0],f['offsets'][j][1]
        cls=z['end'][0]+z['start'][0]
        w=len(allbest[k])
        assert w==f['window']
        assert rows[k]['local'][w]==dict(window=w,chars=[a,b],tokens=[i,j],raw=-val,cls=cls,
                                          margin=-val-cls,text=text[a:b])
        allbest[k].append((val,val+cls,w,text[a:b]))
    assert sum(map(len,allbest.values()))==130
    summary=load('summary155.json')
    for mode,col in [('first',2),('max_raw',0),('max_minus_cls',1)]:
        metrics=collections.Counter()
        for k in ids:
            cand=allbest[k]
            assert len(cand)==len(rows[k]['local'])
            _,_,w,t=min(cand,key=lambda x:(x[col],x[2]))
            ref=[words(g['text']) for g in src[k][1] if words(g['text'])] or [[]]
            em=int(words(t) in ref)
            f=max(fscore(words(t),r) for r in ref)
            result=rows[k]['answers'][mode]
            assert (w,t,em)==(result['window'],result['text'],result['em']) and abs(f-result['f1'])<1e-12
            base=int(words(cand[0][-1]) in ref)
            metrics.update(dict(correct=em,EM=100*em/128,F1=100*f/128,changed=int(t!=cand[0][-1]),
                                later=int(w>0),gains=int(em>base),losses=int(em<base)))
        assert metrics.keys()==summary[mode].keys()
        assert all(abs(v-summary[mode][k])<1e-10 for k,v in metrics.items())
    names=['protocol155.json','protocol154.json','config.json','resources.json','selected.json',
           'overlap_features.json','overlap_logits.json','official_evaluate.py','formal_eval_input.json',
           'run.py','overlap.py','merge.py','verify_merge.py']
    hashes={p:digest(p) for p in names}
    report=dict(inputs=hashes,data_sha256=digest(path),outputs={p:digest(p) for p in ['merged.json','summary155.json']},
                cache_key=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                windows=130,policy_answers=384,summary_fields=21,
                multi={k:len(set(tuple(x['chars']) for x in r['local'])) for k,r in rows.items() if len(r['local'])>1})
    Path('checks155.json').write_text(json.dumps(report,indent=2))
    print(report['multi'],'130 local winners, 384 answers and 21 fields passed')

if __name__=='__main__':
    main()
