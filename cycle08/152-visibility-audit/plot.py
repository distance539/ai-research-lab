from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
s=json.loads((R/'visibility_summary.json').read_text())
fig,ax=plt.subplots(figsize=(11.2,6.3),dpi=150)
v=[s['strata']['visible']['n'],s['strata']['exact_span']['n'],s['strata']['visible']['hits']]
ax.bar(['Visible gold','Legal gold span','EM correct'],v,color=['#16799f','#209f91','#e9a144'])
for i,n in enumerate(v):ax.text(i,n+2,str(n),ha='center')
ax.set(ylim=(0,145),ylabel='Questions (fixed denominator 128)',title='Frozen QA development sample: visibility vs prediction')
fig.tight_layout();(R.parent/'images').mkdir(exist_ok=True);fig.savefig(R.parent/'images/visibility_results.png');plt.close(fig)
