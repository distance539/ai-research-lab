"""Deterministic class reweighting of frozen real predictions; no fitting."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def main():
 p=json.loads((R/'protocol151.json').read_text()); rows=json.loads((R/'threshold_rows.json').read_text())['development'];t=p['threshold'];rates={}
 for a in [True,False]:
  group=[r for r in rows if r['answerable']==a];n=len(group)
  answered=[r for r in group if r['margin']<=t]
  rates[str(a)]=dict(n=n,answered=len(answered)/n,correct=sum(r['em'] for r in answered)/n if a else (n-len(answered))/n,wrong=sum(not r['em'] for r in answered)/n if a else len(answered)/n)
 a,u=rates['True'],rates['False'];out=[]
 for pi in p['prevalence']:
  coverage=(1-pi)*a['answered']+pi*u['answered'];error=(1-pi)*a['wrong']+pi*u['wrong']
  out.append(dict(prevalence=pi,em=100*((1-pi)*a['correct']+pi*u['correct']),coverage=coverage,answered_error=error/coverage if coverage else None,false_answer_rate=u['answered'],false_reject_rate=1-a['answered'],false_answer_mass=pi*u['answered']))
 result=dict(rates=rates,scenarios=out,input_sha256=hashlib.sha256((R/'threshold_rows.json').read_bytes()).hexdigest(),confirmation_used=False)
 (R/'prevalence_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
