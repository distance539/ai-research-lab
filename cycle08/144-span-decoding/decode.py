"""Independent teaching decoder; official scorer used unchanged."""
import json,hashlib,argparse,time,resource,sys
from pathlib import Path
from official_evaluate import compute_exact,compute_f1
R=Path(__file__).resolve().parent
def main():
 a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);args=a.parse_args()
 raw=args.data.read_bytes();assert hashlib.sha256(raw).hexdigest()=='80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8'
 source=json.loads(raw);contexts={q['id']:p['context'] for art in source['data'] for p in art['paragraphs'] for q in p['qas']}
 protocol=json.loads((R/'protocol144.json').read_text());assert hashlib.sha256((R/'formal.json').read_bytes()).hexdigest()==protocol['input_sha256']
 rows=json.loads((R/'formal.json').read_text());out=[];t=time.perf_counter()
 for r in rows:
  a,b=r['start_logits'],r['end_logits'];ix=r['context_tokens'];allix=range(len(a));policies={}
  for name in protocol['policies']:
   if name.startswith('independent'):
    pool=allix if name=='independent_all' else ix
    s=max(pool,key=lambda i:(a[i],-i));e=max(pool,key=lambda i:(b[i],-i));count=len(pool)*2
   else:
    pairs=[(a[s]+b[e],-s,-e) for s in ix for e in ix if s<=e and (name=='ordered_context' or e-s<30)]
    score,ns,ne=max(pairs);s,e=-ns,-ne;count=len(pairs)
   valid=s in ix and e in ix and s<=e
   text=contexts[r['id']][r['offsets'][s][0]:r['offsets'][e][1]] if valid else ''
   policies[name]=dict(span=[s,e],score=a[s]+b[e],valid_context_interval=valid,legal30=valid and e-s<30,prediction=text,exact=max(compute_exact(g['text'],text) for g in r['gold_answers']),f1=max(compute_f1(g['text'],text) for g in r['gold_answers']),candidates_or_positions=count)
  assert policies['bounded_context_30']['span']==r['span'] and policies['bounded_context_30']['prediction']==r['prediction']
  out.append(dict(id=r['id'],policies=policies))
 summary={n:dict(invalid=sum(not r['policies'][n]['valid_context_interval'] for r in out),illegal30=sum(not r['policies'][n]['legal30'] for r in out),changed=sum(r['policies'][n]['span']!=r['policies']['bounded_context_30']['span'] for r in out),EM=100*sum(r['policies'][n]['exact'] for r in out)/len(out),F1=100*sum(r['policies'][n]['f1'] for r in out)/len(out),operations=sum(r['policies'][n]['candidates_or_positions'] for r in out)) for n in protocol['policies']}
 (R/'decode_rows.json').write_text(json.dumps(out,indent=2)+'\n');(R/'decode_results.json').write_text(json.dumps(summary,indent=2)+'\n');(R/'decode_env.json').write_text(json.dumps(dict(seconds=time.perf_counter()-t,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=sys.platform,python=sys.version),indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
