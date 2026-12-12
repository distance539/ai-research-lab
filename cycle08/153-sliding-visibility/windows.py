"""Independent teaching coverage analysis; no model output selection."""
import argparse,time,platform,sys,resource
from pathlib import Path
from run import read,put,h,dataset

def main():
 from transformers import AutoTokenizer
 p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=Path('cache'));p.add_argument('--data',type=Path,default=Path('dev-v2.0.json'));a=p.parse_args()
 md=a.cache/read('resources.json')['model_revision']
 for f in read('resources.json')['files']:
  if '/resolve/' in f['url']:assert h((md/f['name']).read_bytes())==f['sha256']
 tok=AutoTokenizer.from_pretrained(md,local_files_only=True);ids=read('selected.json');lookup={q['id']:(p,q) for art in dataset(a.data) for p in art['paragraphs'] for q in p['qas'] if q['id'] in ids};rows=[];start=time.perf_counter()
 for id in ids:
  p,q=lookup[id];question=tok.convert_tokens_to_string(tok.tokenize(q['question'])[:64]);enc=tok(question,p['context'],max_length=384,truncation='only_second',stride=128,return_overflowing_tokens=True,return_offsets_mapping=True);windows=[]
  for k,offset in enumerate(enc['offset_mapping']):
   ix=[i for i,s in enumerate(enc.sequence_ids(k)) if s==1 and offset[i][1]>offset[i][0]];windows.append({'offsets':offset,'context_tokens':ix,'input_tokens':len(enc['input_ids'][k])})
  flags=[];legal=[]
  for g in q['answers']:
   lo=g['answer_start'];hi=lo+len(g['text']);flags.append([w['offsets'][w['context_tokens'][0]][0]<=lo and hi<=w['offsets'][w['context_tokens'][-1]][1] for w in windows]);legal.append([any(w['offsets'][s][0]==lo and w['offsets'][e][1]==hi for s in w['context_tokens'] for e in w['context_tokens'] if s<=e<s+30) for w in windows])
  rows.append({'id':id,'context_sha256':h(p['context'].encode()),'gold_answers':q['answers'],'windows':windows,'visible':flags,'legal':legal})
 summary={'n':len(rows),'first_features':len(rows),'all_features':sum(len(r['windows']) for r in rows),'multiwindow_questions':sum(len(r['windows'])>1 for r in rows)}
 for field in ['visible','legal']:
  summary[field]={mode:sum(any((f[0] if mode=='first' else any(f)) for f in r[field]) for r in rows) for mode in ['first','all']}
  summary[field]['gain']=summary[field]['all']-summary[field]['first']
  summary[field]['reference_first']=sum(f[0] for r in rows for f in r[field]);summary[field]['reference_all']=sum(any(f) for r in rows for f in r[field])
 summary['first_tokens']=sum(r['windows'][0]['input_tokens'] for r in rows);summary['all_tokens']=sum(w['input_tokens'] for r in rows for w in r['windows'])
 put('window_rows.json',rows);put('window_summary.json',summary);put('window_env.json',{'seconds':time.perf_counter()-start,'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),'python':sys.version,'platform':platform.platform(),'cache_key':h(''.join(h((Path(__file__).parent/n).read_bytes()) for n in ['windows.py','protocol153.json','resources.json','config.json','selected.json']).encode())});print(summary)
if __name__=='__main__':main()
