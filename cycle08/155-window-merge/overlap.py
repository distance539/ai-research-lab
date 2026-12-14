"""Frozen overlap experiment: real QA forward passes, no answer aggregation."""
import argparse,time,sys,platform,resource,statistics
from pathlib import Path
from run import read,put,h,dataset,R

def main():
 import torch,transformers
 from transformers import AutoTokenizer,AutoModelForQuestionAnswering
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=Path('cache'));p.add_argument('--data',type=Path,default=Path('dev-v2.0.json'));a=p.parse_args()
 cfg=read('protocol154.json');res=read('resources.json');md=a.cache/res['model_revision']
 for f in res['files']:
  if '/resolve/' in f['url']:assert h((md/f['name']).read_bytes())==f['sha256']
 ids=read('selected.json');lookup={q['id']:(p,q) for art in dataset(a.data) for p in art['paragraphs'] for q in p['qas'] if q['id'] in ids}
 tok=AutoTokenizer.from_pretrained(md,local_files_only=True);torch.manual_seed(142);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
 model=AutoModelForQuestionAnswering.from_pretrained(md,local_files_only=True,attn_implementation='eager').eval()
 features={};batches={};summaries={}
 for overlap in cfg['overlaps']:
  rows=[]
  for id in ids:
   para,q=lookup[id];question=tok.convert_tokens_to_string(tok.tokenize(q['question'])[:64]);enc=tok(question,para['context'],max_length=384,truncation='only_second',stride=overlap,return_overflowing_tokens=True,return_offsets_mapping=True)
   for k,offset in enumerate(enc['offset_mapping']):
    ix=[j for j,s in enumerate(enc.sequence_ids(k)) if s==1 and offset[j][1]>offset[j][0]]
    rows.append({'id':id,'window':k,'input_ids':enc['input_ids'][k],'token_type_ids':enc['token_type_ids'][k],'offsets':offset,'context_tokens':ix,'gold_answers':q['answers'],'context_sha256':h(para['context'].encode())})
  features[overlap]=rows;batches[overlap]=[]
  for b in range(0,len(rows),8):
   chunk=rows[b:b+8];batches[overlap].append(tok.pad([{k:r[k] for k in ['input_ids','token_type_ids']} for r in chunk],padding=True,return_tensors='pt'))
  visible=set();refs=set()
  for r in rows:
   low=r['offsets'][r['context_tokens'][0]][0];high=r['offsets'][r['context_tokens'][-1]][1]
   for gi,g in enumerate(r['gold_answers']):
    if low<=g['answer_start'] and g['answer_start']+len(g['text'])<=high:visible.add(r['id']);refs.add((r['id'],gi))
  summaries[overlap]={'features':len(rows),'input_tokens':sum(len(r['input_ids']) for r in rows),'padded_tokens':sum(x['input_ids'].numel() for x in batches[overlap]),'visible_questions':len(visible),'visible_references':len(refs),'forward_seconds':[],'shapes':[list(x['input_ids'].shape) for x in batches[overlap]]}
 # Warm-up first eight frozen questions; no test data accessed.
 with torch.inference_mode():model(**batches[0][0])
 start=time.perf_counter();logits={}
 for order in cfg['repeat_orders']:
  for overlap in order:
   saved=[];elapsed=0
   for x in batches[overlap]:
    t=time.perf_counter()
    with torch.inference_mode():z=model(**x)
    elapsed+=time.perf_counter()-t
    assert torch.isfinite(z.start_logits).all() and torch.isfinite(z.end_logits).all()
    saved.extend([{'start':s.tolist(),'end':e.tolist()} for s,e in zip(z.start_logits,z.end_logits)])
   summaries[overlap]['forward_seconds'].append(elapsed)
   if overlap not in logits:logits[overlap]=saved
   else:assert logits[overlap]==saved
   assert time.perf_counter()-start<1800
 for v in summaries.values():v['median_seconds']=statistics.median(v['forward_seconds'])
 put('overlap_features.json',features);put('overlap_logits.json',logits);put('overlap_summary.json',summaries)
 put('overlap_env.json',{'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,'platform':platform.platform(),'device':'cpu','dtype':'float32','peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),'cache_key':h(''.join(h((R/n).read_bytes()) for n in ['overlap.py','protocol154.json','resources.json','config.json','selected.json']).encode())})
 print(summaries)
if __name__=='__main__':main()
