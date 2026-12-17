"""Paired append sensitivity. No semantic labels."""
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

import torch,time,platform,transformers
from transformers import AutoTokenizer,AutoModelForQuestionAnswering

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--data',type=Path,default=Path('dev-v2.0.json'))
    args=p.parse_args()
    res=read('resources.json')
    md=args.cache/res['model_revision']
    for f in res['files']:
        if '/resolve/' in f['url']: assert h((md/f['name']).read_bytes())==f['sha256']
    cfg=read('protocol.json')
    assert read('smoke_env.json')['forward_seconds']*48<1800
    ids=read('selected.json')
    src={q['id']:(a['title'],p['context'],q['question']) for a in dataset(args.data)
         for p in a['paragraphs'] for q in p['qas'] if q['id'] in ids}
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    tok=AutoTokenizer.from_pretrained(md,local_files_only=True)
    model=AutoModelForQuestionAnswering.from_pretrained(md,local_files_only=True,attn_implementation='eager').eval()
    L=cfg['width']
    rows={}
    docs={k:tok(src[k][1],add_special_tokens=False,return_offsets_mapping=True) for k in ids}
    def segment(j,cap):
        doc=docs[j]
        return dict(source=j,ids=doc.input_ids[:cap],offset=doc.offset_mapping[:cap],full=len(doc.input_ids))
    for k in ids:
        q=tok.encode(src[k][2],add_special_tokens=False)[:64]
        n=cfg['append_cap']
        scores={j:len(set(q).intersection(docs[j].input_ids[:n])) for j in ids
                if src[j][0]!=src[k][0] and len(docs[j].input_ids)>=n}
        rows[k]=dict(q=[101]+q+[102],a=segment(k,cfg['original_cap']),scores=scores,
                     low_seg=segment(min(scores,key=scores.get),n),high_seg=segment(max(scores,key=scores.get),n))
    times={}
    for mode in ['base','low','high']:
        seconds=0
        for i in range(0,128,8):
            batch=ids[i:i+8]
            inputs=[]
            for k in batch:
                r=rows[k]
                tail=r['a']['ids']+(r[mode+'_seg']['ids'] if mode!='base' else [])+[102]
                assert len(r['q'])+len(tail)<=L
                inputs.append(dict(input_ids=r['q']+tail,token_type_ids=[0]*len(r['q'])+[1]*len(tail)))
            x=tok.pad(inputs,padding='max_length',max_length=L,return_tensors='pt')
            assert x.input_ids.shape==(8,L)
            t=time.perf_counter()
            with torch.inference_mode(): y=model(**x)
            seconds+=time.perf_counter()-t
            for j,k in enumerate(batch):
                r=rows[k]
                z=r[mode]=dict(start=y.start_logits[j].tolist(),end=y.end_logits[j].tolist())
                pos=len(r['q'])
                for name in (['a'] if mode=='base' else ['a',mode+'_seg']):
                    u=r[name]['source']
                    end=pos+len(r[name]['ids'])
                    f=dict(context_tokens=list(range(pos,end)),offsets=[None]*pos+r[name]['offset'],
                           input_ids=inputs[j]['input_ids'],window=name)
                    z[name]=best(f,z,src[u][1],30)
                    pos=end
        times[mode]=seconds
    stats={}
    for mode in ['low','high']:
        for r in rows.values():
            z=r[mode]
            z['winner']=max(['a',mode+'_seg'],key=lambda name:z[name]['raw'])
            z['flip']=z[z['winner']]['text']!=r['base']['a']['text']
        stats[mode]=dict(flips=sum(r[mode]['flip'] for r in rows.values()),
                         donor=sum(r[mode]['winner']!='a' for r in rows.values()))
    stats['both']=sum(r['low']['flip'] and r['high']['flip'] for r in rows.values())
    stats['delta']=(stats['high']['flips']-stats['low']['flips'])/128
    put('rows.json',rows)
    put('summary.json',stats)
    print(stats)
    key=h(b''.join((R/n).read_bytes() for n in ['append.py','protocol.json','run.py','config.json','resources.json','selected.json','pools.json']))
    put('env.json',dict(seconds=times,cache_key=key,shape=[8,L],device='cpu',python=sys.version,
        torch=torch.__version__,transformers=transformers.__version__,platform=platform.platform(),
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)))
if __name__=='__main__':main()
