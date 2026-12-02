import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent;x=json.loads((r/'audit_result.json').read_text());f,ax=plt.subplots(figsize=(10,5.625));v=[x['exact_hits'],x['partial'],x['zero_overlap']];bars=ax.bar(['Exact match','Partial token overlap','Zero token overlap'],v,color=['#258697','#e7a139','#7c8795'])
for b,n in zip(bars,v):ax.text(b.get_x()+b.get_width()/2,n+1,str(n),ha='center')
ax.set(ylabel='Questions',ylim=(0,128),title='128 answerable development questions | first window');f.tight_layout();(r.parent/'images').mkdir(exist_ok=True);f.savefig(r.parent/'images/baseline_results.png',dpi=168)
