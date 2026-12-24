import subprocess,sys,json,time,hashlib,pathlib
D=pathlib.Path(sys.argv[1])
logs=json.loads(pathlib.Path("execution.json").read_text()) if sys.argv[2] in ('check','ranks') else []
for action in sys.argv[2:]:
 args=['run.py',action,'--cache',str(D),'--data',str(D/'dev-v2.0.json')] if action not in ('check','ranks') else [('check.py' if action=='check' else 'ranks.py'),str(D/'dev-v2.0.json')]
 t=time.monotonic()
 p=subprocess.run([sys.executable,'-B',*args],capture_output=True,text=True)
 logs.append(dict(command='python -B '+' '.join(args).replace(str(D),'DATA_DIR'),exit=p.returncode,stdout=p.stdout,stderr=p.stderr.replace(str(D),'DATA_DIR'),seconds=time.monotonic()-t))
 print(logs[-1],flush=True)
 pathlib.Path('execution.json').write_text(json.dumps(logs,indent=2))
 if p.returncode:sys.exit(p.returncode)
 if action=='smoke':
  m=json.load(open('smoke_env.json'));assert m['forward_seconds']*16<1800 and m['peak_rss_bytes']<6e9
