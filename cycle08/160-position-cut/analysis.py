import json,hashlib
b=open('rows.json','rb').read()
out={'sha256':hashlib.sha256(b).hexdigest(),'retained':[],'returns':[],'tokens':[0,0]}
for k,r in json.loads(b).items():
 x,y,z=[r[m][r[m]['winner']] for m in ['ab','ba','bc']]
 for i,n in enumerate('ac'):out['tokens'][i]+=len(r[n]['ids'])
 if x['text']==z['text']!=y['text']:out['returns'].append(k)
 if y['text']!=z['text'] and (y['window']=='b' or y['chars'][1]<=r['c']['offset'][-1][1]):
  def gap(m):
   def score(w):
    i,j=w['tokens']
    return r[m]['start'][i]+r[m]['end'][j]
   return score(y)-score(z)
  out['retained'].append([k,x['text'],y['text'],z['text'],y['tokens'],z['tokens'],gap('ba'),gap('bc'),len(r['q']),len(r['a']['ids'])])
print(json.dumps(out))
