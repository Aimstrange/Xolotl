import runpy,time,sys,json,urllib.request,pathlib
root=pathlib.Path(__file__).resolve().parent
b=runpy.run_path(str(root/'prompts.py'))
port,mode=sys.argv[1:3]
for iteration in range(2):
 for case in ('PROSE','COPY','LONG_CODE'):
  prompt=f'Document {case.lower()} {iteration+1}.\n\n'+b[case]
  payload=dict(model='deepseek-v4.1-flash-1214',messages=[dict(role='user',content=prompt)],temperature=0,reasoning_effort='none',seed=1234,max_tokens=256,stream=True,stream_options={'include_usage':True})
  req=urllib.request.Request('http://127.0.0.1:'+port+'/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
  t=time.monotonic();first=None;out='';usage={};last=t
  with urllib.request.urlopen(req,timeout=240) as r:
   for line in r:
    if not line.startswith(b'data:') or b'[DONE]' in line: continue
    e=json.loads(line[5:])
    if e.get('error'):raise RuntimeError(e['error'])
    if e.get('usage'):usage=e['usage']
    if e.get('choices'):
     tok=e['choices'][0]['delta'].get('content') or ''
     if tok:
      last=time.monotonic();first=first or last;out+=tok
  (pathlib.Path.cwd()/f'{mode}-{case}-{iteration}.txt').write_text(out)
  n=usage.get('completion_tokens',0)
  print(json.dumps(dict(mode=mode,case=case,iteration=iteration,usage=usage,ttft=round(first-t,3),tps=round((n-1)/(last-first),2),total=round(last-t,3),sample=out[:60])),flush=True)
