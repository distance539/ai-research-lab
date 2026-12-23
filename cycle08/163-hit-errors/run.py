"""Frozen answerable-only first-window baseline. All paths explicit and portable."""
import argparse,hashlib,json,time,sys,platform,resource,unicodedata,subprocess
from pathlib import Path
R=Path(__file__).resolve().parent
def h(b):return hashlib.sha256(b).hexdigest()
def read(n):return json.loads((R/n).read_text())
def put(n,v):(R/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def freeze(n,v):
 if (R/n).exists():assert read(n)==v,n
 else:put(n,v)
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split())
def dataset(path):
 cfg=read('resources.json');assert h(path.read_bytes())==next(x['sha256'] for x in cfg['files'] if x['name']=='dev-v2.0.json')
 return json.loads(path.read_text())['data']
def register(path):
 data=dataset(path);titles=sorted([x['title'] for x in data],key=lambda s:h(('cycle8:'+s).encode()));group={t:('confirmation' if i%5==0 else 'selection' if i%5==1 else 'development') for i,t in enumerate(titles)}
 # Merge duplicate normalized-context components deterministically by title hash order.
 parent={t:t for t in titles}
 def root(t):
  while parent[t]!=t:t=parent[t]
  return t
 seen={}
 for a in data:
  for p in a['paragraphs']:
   dig=h(norm(p['context']).encode());t=a['title']
   if dig in seen:
    x,y=root(t),root(seen[dig]);winner=min([x,y],key=lambda t:titles.index(t));parent[x]=parent[y]=winner
   else:seen[dig]=t
 pools={k:[] for k in ['development','selection','confirmation']};allrows={}
 for a in data:
  g=group[root(a['title'])]
  for p in a['paragraphs']:
   for q in p['qas']:
    row=dict(id=q['id'],article=h(a['title'].encode()),context_sha256=h(p['context'].encode()),normalized_context_sha256=h(norm(p['context']).encode()),answerable=bool(q['answers']));pools[g].append(row);allrows[q['id']]=(a['title'],p,q)
 for rows in pools.values():rows.sort(key=lambda r:h(('cycle8:q:'+r['id']).encode()))
 for field in ['id','article','normalized_context_sha256']:
  sets=[{x[field] for x in rows} for rows in pools.values()];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
 freeze('pools.json',pools);ids=[x['id'] for x in pools['development'] if x['answerable']][:128];assert len(ids)==128;freeze('selected.json',ids)
 print('pools', {k:len(v) for k,v in pools.items()},'selected',len(ids))
 return allrows
import re
from official_evaluate import compute_exact,compute_f1,normalize_answer
def words(t):return set(re.findall('[a-z0-9]+',t.lower()))
def infer(a):
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForQuestionAnswering
 cfg=read('config.json');res=read('resources.json');md=a.cache/res['model_revision']
 for item in res['files']:
  if '/resolve/' in item['url']:assert h((md/item['name']).read_bytes())==item['sha256']
 allrows=register(a.data)
 docs={r['context_sha256']:allrows[r['id']][1]['context'] for r in read('pools.json')['development']}
 vocab={k:words(v) for k,v in docs.items()}
 ranks={}
 for i in read('selected.json')[:8 if a.action=='smoke' else 128]:
  _,p,q=allrows[i];w=words(q['question']);key=h(p['context'].encode())
  order=sorted(vocab,key=lambda k:(-len(w&vocab[k]),k))
  ranks[i]=dict(top=order[0],rank=order.index(key)+1,overlap=len(w&vocab[order[0]]),docs=len(docs))
 ids=read('selected.json')[:8 if a.action=='smoke' else 128]
 if a.action=='formal':assert read('smoke_env.json')['forward_seconds']*16<1800
 torch.manual_seed(142);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 tok=AutoTokenizer.from_pretrained(md,local_files_only=True);model=AutoModelForQuestionAnswering.from_pretrained(md,local_files_only=True,attn_implementation='eager').eval();out=[];shapes=[];t=time.perf_counter()
 for arm in ['original','retrieved']:
  for b in range(0,len(ids),8):
   subset=ids[b:b+8];data=[allrows[i] for i in subset];qs=[tok.convert_tokens_to_string(tok.tokenize(q['question'])[:64]) for _,p,q in data];cs=[p['context'] for _,p,q in data]
   if arm=='retrieved':cs=[docs[ranks[i]['top']] for i in subset]
   enc=tok(qs,cs,truncation='only_second',max_length=384,padding='max_length',return_offsets_mapping=True,return_tensors='pt');off=enc.pop('offset_mapping');seq=[enc.sequence_ids(i) for i in range(len(data))]
   with torch.inference_mode():z=model(**enc)
   assert torch.isfinite(z.start_logits).all() and torch.isfinite(z.end_logits).all();shapes.append(list(z.start_logits.shape))
   for j,(title,p,q) in enumerate(data):
    ix=[i for i,s in enumerate(seq[j]) if s==1 and off[j,i,1]>off[j,i,0]];starts=z.start_logits[j].tolist();ends=z.end_logits[j].tolist();scores=[(starts[s]+ends[e],s,e) for s in ix for e in ix if s<=e<s+30];score,s,e=max(scores,key=lambda x:(x[0],-x[1],-x[2]));lo,hi=int(off[j,s,0]),int(off[j,e,1]);ctx=cs[j];pred=ctx[lo:hi];gold=q['answers'];visible=arm=="original" and any(int(off[j,ix[0],0])<=g['answer_start'] and g['answer_start']+len(g['text'])<=int(off[j,ix[-1],1]) for g in gold)
    assert all(p['context'][g['answer_start']:g['answer_start']+len(g['text'])]==g['text'] for g in gold)
    refs=[g['text'] for g in gold if normalize_answer(g['text'])] or ['']
    out.append(dict(arm=arm,retrieval=ranks[q['id']],em=max(compute_exact(r,pred) for r in refs),f1=max(compute_f1(r,pred) for r in refs),first=gold[0]['text'] in ctx,any_ref=any(g['text'] in ctx for g in gold),tokens=len(ix),id=q['id'],article_sha256=h(title.encode()),context_sha256=h(ctx.encode()),prediction=pred,gold_answers=gold,span=[s,e],char_span=[lo,hi],score=score,original_visible=visible if arm=='original' else None,context_tokens=ix,offsets=off[j].tolist(),start_logits=starts,end_logits=ends,question_truncated=len(tok.tokenize(q['question']))>64))
 elapsed=time.perf_counter()-t;put(a.action+'.json',out);put(a.action+'_env.json',dict(forward_seconds=elapsed,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),shapes=shapes,python=sys.version,torch=torch.__version__,transformers=transformers.__version__,platform=platform.platform(),device='cpu',cache_key=h((a.action+''.join(h((R/n).read_bytes()) for n in ['run.py','config.json','resources.json','pools.json','selected.json'])).encode())))
 print(a.action,len(out),elapsed)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['fetch','register','smoke','formal']);p.add_argument('--cache',type=Path,default=Path('cache'));p.add_argument('--data',type=Path,default=Path('dev-v2.0.json'));a=p.parse_args()
 if a.action=='fetch':
  for item in read('resources.json')['files']:
   if item['name'] in ['squad_repo.json','LICENSE','evaluate-v2.0.py']:continue
   target=a.cache/read('resources.json')['model_revision']/item['name'] if '/resolve/' in item['url'] else a.data;target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists():subprocess.run(['curl','-L','--fail',item['url'],'-o',str(target)],check=True)
   assert h(target.read_bytes())==item['sha256']
 elif a.action=='register':register(a.data)
 else:infer(a)
if __name__=='__main__':main()
