"""Independent cost-sensitive decision analysis; does not fit development."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
load=lambda n:json.loads((R/n).read_text())
def ledger(rows,t):
 fr=fa=we=ok=tn=0
 for r in rows:
  reject=r['margin']>t
  if r['answerable']:
   if reject:fr+=1
   elif r['em']:ok+=1
   else:we+=1
  elif reject:tn+=1
  else:fa+=1
 n=len(rows);answered=fa+we+ok
 return dict(n=n,false_reject=fr,false_answer=fa,wrong_extraction=we,correct_answer=ok,correct_reject=tn,coverage=answered/n,answered_error=(fa+we)/answered if answered else None,em=100*(ok+tn)/n)
def main():
 data=load('threshold_rows.json');s=data['selection'];ts=[min(r['margin'] for r in s)-1]+sorted({r['margin'] for r in s});out=[];curves=[]
 for weight in load('protocol150.json')['costs']:
  curve=[]
  for t in ts:
   v=ledger(s,t);v.update(threshold=t,cost=(v['false_reject']+weight*v['false_answer']+v['wrong_extraction'])/len(s));curve.append(v)
  best=min(curve,key=lambda x:(x['cost'],x['threshold']));dev=ledger(data['development'],best['threshold']);dev['cost']=(dev['false_reject']+weight*dev['false_answer']+dev['wrong_extraction'])/dev['n'];out.append(dict(false_answer_cost=weight,selection=best,development=dev));curves.append(dict(weight=weight,selection=curve))
 for name,v in [('tradeoff_results.json',out),('tradeoff_curves.json',curves)]: (R/name).write_text(json.dumps(v,indent=2)+'\n')
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
