import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;s=json.loads((R/'metric_results.json').read_text());plt.rcParams.update({'font.size':13})
fig,ax=plt.subplots(1,2,figsize=(16,9));v=[100*s['raw_exact']/s['n'],100*s['em_hits']/s['n'],s['f1_percent']]
ax[0].bar(['Raw exact','Official EM','Token F1'],v,color=['#748398','#248dad','#d99230']);ax[0].set_ylim(0,105);ax[0].set_ylabel('Score / 100')
for i,y in enumerate(v):ax[0].text(i,y+1,f'{y:.2f}',ha='center')
w=[s['em_hits'],s['partial'],s['zero']];ax[1].bar(['EM = 1','Partial F1','F1 = 0'],w,color=['#328b70','#d99230','#748398']);ax[1].set_ylim(0,128);ax[1].set_ylabel('Questions')
for i,y in enumerate(w):ax[1].text(i,y+1,str(y),ha='center')
fig.suptitle('Same 128 frozen predictions: scoring changes, answers do not');fig.text(.5,.03,'Source: metric_results.json | 21 source articles | descriptive, no confidence intervals',ha='center');fig.tight_layout(rect=[0,.06,1,.94]);(R.parent/'images').mkdir(exist_ok=True);fig.savefig(R.parent/'images/metric_results.png',dpi=105)
