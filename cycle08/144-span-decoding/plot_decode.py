import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
r=json.loads((R/'decode_results.json').read_text());fig,ax=plt.subplots(figsize=(11.2,6.3));xs=list(range(4));ax.bar([x-.18 for x in xs],[v['EM'] for v in r.values()],.36,label='EM');ax.bar([x+.18 for x in xs],[v['F1'] for v in r.values()],.36,label='F1');ax.set_xticks(xs,['All independent','Context independent','Ordered context','Bounded 30']);ax.set_ylim(0,100);ax.set_ylabel('Score (%)');ax.set_title('Frozen 128 answerable development questions');ax.legend();fig.tight_layout();(R.parent/'images').mkdir(exist_ok=True);fig.savefig(R.parent/'images'/'decode_results.png',dpi=150)
