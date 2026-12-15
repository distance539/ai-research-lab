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
    src={q['id']:(p['context'],q) for a in dataset(args.data) for p in a['paragraphs']
         for q in p['qas'] if q['id'] in ids}
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    tok=AutoTokenizer.from_pretrained(md,local_files_only=True)
    model=AutoModelForQuestionAnswering.from_pretrained(md,local_files_only=True,attn_implementation='eager').eval()
    assert (model.config.hidden_size,model.config.intermediate_size,model.config.num_hidden_layers)==(384,1536,12)
    rows={}
    for k in ids:
        text,q=src[k]
        question=tok.encode(q['question'],add_special_tokens=False)[:64]
        doc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        cost=len(question)+3
        n=min(len(doc.input_ids),*(sum(cfg[m])-cost*len(cfg[m]) for m in cfg['order']))
        rows[k]=dict(length=len(doc.input_ids),prefix=n,question=question)
        for m in cfg['order']:
            slots=rows[k][m]=[]
            a=0
            for w,L in enumerate(cfg[m]):
                b=min(n,a+L-cost)
                inp=[101]+question+[102]+doc.input_ids[a:b]+[102]
                mask=list(range(cost-1,len(inp)-1))
                slots.append(dict(window=w,input_ids=inp,context_tokens=mask,
                    offsets=[[0,0]]*(cost-1)+doc.offset_mapping[a:b]+[[0,0]],width=L))
                a=b
            assert a==n
    summary={}
    timing={}
    for m in cfg['order']:
        seconds=0
        for w,L in enumerate(cfg[m]):
            for i in range(0,len(ids),8):
                batch=ids[i:i+8]
                slots=[rows[k][m][w] for k in batch]
                x=tok.pad([dict(input_ids=s['input_ids'],token_type_ids=[0]*(len(rows[k]['question'])+2)+
                    [1]*(len(s['context_tokens'])+1)) for k,s in zip(batch,slots)],padding='max_length',max_length=L,return_tensors='pt')
                assert x.input_ids.shape==(8,L)
                t=time.perf_counter()
                with torch.inference_mode():z=model(**x)
                seconds+=time.perf_counter()-t
                for j,(k,s) in enumerate(zip(batch,slots)):
                    s.update(start=z.start_logits[j].tolist(),end=z.end_logits[j].tolist())
                    if s['context_tokens']:s['winner']=best(s,s,src[k][0],30)
        timing[m]=seconds
        pred={}
        for k,r in rows.items():
            win=max((s['winner'] for s in r[m] if 'winner' in s),key=lambda v:v['raw'])
            pred[k]=win['text']
            visible=any(s['offsets'][ix[0]][0]<=g['answer_start'] and
                g['answer_start']+len(g['text'])<=s['offsets'][ix[-1]][1]
                for s in r[m] if (ix:=s['context_tokens']) for g in src[k][1]['answers'])
            r[m+'_answer']=dict(text=pred[k],window=win['window'],visible=visible)
        em,f1=get_raw_scores([{'paragraphs':[{'qas':[v[1] for v in src.values()]}]}],pred)
        for k,r in rows.items():r[m+'_answer'].update(em=em[k],f1=f1[k])
        summary[m]=dict(correct=sum(em.values()),F1=sum(f1.values())*100/128,
            visible=sum(r[m+'_answer']['visible'] for r in rows.values()),
            tokens=sum(len(s['input_ids']) for r in rows.values() for s in r[m]),
            mac=sum(12*768*L*(2304+L) for L in cfg[m]))
    pairs=[(r['long_answer'],r['split_answer']) for r in rows.values()]
    summary.update(long_only=sum(a['em']>b['em'] for a,b in pairs),split_only=sum(a['em']<b['em'] for a,b in pairs),
        changed=sum(a['text']!=b['text'] for a,b in pairs),cut=sum(r['prefix']<r['length'] for r in rows.values()),
        second=sum(bool(r['split'][1]['context_tokens']) for r in rows.values()))
    put('rows.json',rows)
    put('summary.json',summary)
    put('env.json',dict(seconds=timing,rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        python=sys.version,platform=platform.platform(),torch=torch.__version__,transformers=transformers.__version__,
        cache_key=h(''.join(h((R/n).read_bytes()) for n in ['budget.py','run.py','official_evaluate.py','protocol.json','resources.json','selected.json','environment.lock.txt']).encode())))
    print(summary,timing)
if __name__=='__main__':main()
