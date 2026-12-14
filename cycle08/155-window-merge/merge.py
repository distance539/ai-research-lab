"""Compare question-level selection on frozen QA logits."""
import argparse,resource,sys
from pathlib import Path
from run import read,put,h,dataset,R
from official_evaluate import get_raw_scores

def best(f,z,text,limit):
    ix=f['context_tokens']
    assert ix==list(range(ix[0],ix[-1]+1)) and f['input_ids'][0]==101
    score,i,j=max(((z['start'][i]+z['end'][j],i,j)
                   for i in ix for j in range(i,min(i+limit,ix[-1]+1))),key=lambda x:x[0])
    a,b=f['offsets'][i][0],f['offsets'][j][1]
    null=z['start'][0]+z['end'][0]
    return dict(window=f['window'],tokens=[i,j],chars=[a,b],text=text[a:b],
                raw=score,cls=null,margin=score-null)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--data',type=Path,default=Path('dev-v2.0.json'))
    cfg=read('protocol155.json')
    ids=read('selected.json')
    rows={k:dict(local=[],answers={}) for k in ids}
    texts={q['id']:p['context'] for art in dataset(cli.parse_args().data)
           for p in art['paragraphs'] for q in p['qas'] if q['id'] in rows}
    key=str(cfg['overlap'])
    for f,z in zip(read('overlap_features.json')[key],read('overlap_logits.json')[key],strict=True):
        k=f['id']
        assert h(texts[k].encode())==f['context_sha256']
        local=rows[k]['local']
        assert len(local)==f['window']
        local.append(best(f,z,texts[k],cfg['span']))
    summary={}
    for policy,field in zip(cfg['policies'],[None,'raw','margin'],strict=True):
        preds={}
        for k,r in rows.items():
            local=r['local']
            chosen=max(local,key=lambda v:v[field]) if field else local[0]
            preds[k]=chosen['text']
            r['answers'][policy]=dict(window=chosen['window'],text=preds[k])
        em,f1=get_raw_scores(read('formal_eval_input.json')['data'],preds)
        for k,r in rows.items():
            r['answers'][policy].update(em=em[k],f1=f1[k])
        pairs=[(r['answers']['first'],r['answers'][policy]) for r in rows.values()]
        summary[policy]=dict(correct=sum(em.values()),EM=100*sum(em.values())/len(ids),
           F1=100*sum(f1.values())/len(ids),changed=sum(a['text']!=b['text'] for a,b in pairs),
           later=sum(b['window']>0 for a,b in pairs),gains=sum(a['em']<b['em'] for a,b in pairs),
           losses=sum(a['em']>b['em'] for a,b in pairs))
    put('merged.json',rows)
    put('summary155.json',summary)
    print(summary)
    print('rss_bytes',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
if __name__=='__main__':
    main()
