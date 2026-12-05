import json,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--output',default='error_slices.png');a=p.parse_args()
x=json.loads((Path(__file__).resolve().parent/'slice_results.json').read_text())
f,axes=plt.subplots(1,2,figsize=(12,6.75),dpi=140)
for ax,key,title in zip(axes,['answer_bin','input_bin'],['Shortest normalized gold (words)','Visible context (wordpieces)']):
 g=x['slices'][key];labels=list(g);v=[100*g[k]['errors']/g[k]['n'] for k in labels]
 ax.bar(labels,v,color=['#166b91','#20a5a5','#cf8737']);ax.set_ylim(0,45);ax.set_title(title);ax.set_ylabel('EM error rate (%)')
 for i,k in enumerate(labels):ax.text(i,v[i]+1,str(g[k]['errors'])+'/'+str(g[k]['n']),ha='center')
f.suptitle('128 frozen development questions: descriptive slices');f.tight_layout();f.savefig(a.output)
