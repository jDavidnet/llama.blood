"""Benchmark one engine and cache setup per label. Run it in the folder with the model files. See README.md."""
import sys,json,os,time,subprocess as sp,urllib.request as http,socket,pathlib,hashlib,traceback,threading
P=pathlib.Path
HERE=P(__file__).resolve().parent
RESULTS=HERE/'results'
BLOOD=HERE.parents[1]/'blood_cpp.exe'
model=next(P().glob('*00001*.gguf'))
draft=next(P().glob('mtp-*.gguf'))
prompt='Write a Python function that merges two sorted lists, then explain its time complexity.\n\nHere is the function:\n'
flags=sp.CREATE_NO_WINDOW
clock=time.perf_counter
def gpu():
 return list(map(int,sp.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],creationflags=flags).decode().splitlines()[0].split(',')))
def run(label,n,repeat,name,text=prompt):
 if 'pin' in label and 'hybrid' not in label:
  raise ValueError('Full pinning exhausted RAM headroom on the test machine. Use the hybrid trial.')
 if 'pin' in label:
  import ctypes
  mem=(ctypes.c_ulonglong*8)()
  mem[0]=ctypes.sizeof(mem)
  if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<24*1024**3:
   raise RuntimeError('Limited RAM headroom for the pinned trial')
 pre=gpu(); samples=[];stop=threading.Event();low=threading.Event()
 def sample():
  while not stop.wait(.5):
   samples.append(gpu())
   if 'pin' in label and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) and mem[2] < 1024**3:
    low.set()
    if proc.poll()==None:proc.terminate()
    break
 th=threading.Thread(target=sample,daemon=True)
 exe=next(P('patched').rglob('llama-server.exe')) if label.startswith('chonk') else P('cpp/llama-server.exe')
 blood=label.startswith('blood')
 with socket.socket() as sock:
  sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 url=f'http://127.0.0.1:{port}'
 if blood:
  cmd=[str(BLOOD),'generate',str(model),'--prompt',text,'-n',str(n),'--ignore-eos','--json','--chonk' if 'lru' in label else '--qwen4']
  if repeat>1:cmd+=['--repeat']
 else:
  cmd=[str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),'-c','16384','-np','1','-ngl','99','-t','12','-tb','12','-b','256','-ub','128','--lazy-mode','on','--load-mode','mmap','--no-warmup','--fit-target','8800','-fa','on','--cache-ram','0','-lv','4']
  if 'cpu' in label:cmd+=['-cmoe']
  elif 'split' in label:cmd+=['-ncmoe','21']
  elif 'hybrid' in label:cmd+=['-ncmoe','24','--moe-cache-mib','3244','--moe-cache-cpu-share','0']
  elif 'fixed' in label:cmd+=['-cmoe','--moe-cache-mib','8640','--moe-cache-cpu-share','0']
  else:cmd+=['--moe-cache-fit']
  if 'mtp' in label:cmd+=['--spec-type','draft-mtp','--spec-draft-model',str(draft),'--spec-draft-n-max','2']
 env=os.environ.copy()
 if label.startswith('chonk'):env.update(LLAMA_CHONK_MOE_PREFETCH='0',LLAMA_CHONK_SPMOE_PREFETCH='0',CHONK_FATE_PREFETCH='0')
 if 'pin' in label:env['LLAMA_MOE_PIN_EXPERTS']='1'
 if 'small' in label:cmd[cmd.index('-c')+1]='2048'
 result=dict(label=label,name=name,cmd=cmd,prompt=text,before=pre,rows=[],overrides={k:v for k,v in env.items() if k in ("LLAMA_CHONK_MOE_PREFETCH","LLAMA_CHONK_SPMOE_PREFETCH","CHONK_FATE_PREFETCH","LLAMA_MOE_PIN_EXPERTS")})
 with open(RESULTS/(name+'.log'),'wb') as log:
  t=clock()
  proc=sp.Popen(cmd,stdout=sp.PIPE if blood else log,stderr=log,creationflags=flags,env=env)
  th.start()
  try:
   if blood:
    raw=proc.communicate(timeout=480)[0]
    if proc.returncode:raise ValueError(proc.returncode)
    for line in raw.splitlines():
     d=json.loads(line);d['tps']=(len(d['tokens'])-1)*1000/d['decode_ms'];result['rows'].append(d)
   else:
    while True:
     if proc.poll()!=None:raise RuntimeError(proc.returncode)
     if clock()-t>240:raise TimeoutError('startup')
     try:
      with http.urlopen(url+'/health',timeout=1) as r:
       if r.status==200:break
     except OSError:time.sleep(.1)
    result['ready_ms']=(clock()-t)*1000
    def post(path,obj):return http.urlopen(http.Request(url+path,json.dumps(obj).encode(),{'Content-Type':'application/json'}),timeout=300)
    prompt_ids=json.load(post('/tokenize',dict(content=text,add_special=False)))['tokens']
    for j in range(repeat):
     t1=clock();first=None;ids=[];out='';last=None
     with post('/completion',dict(prompt=prompt_ids,n_predict=n,temperature=0,seed=42,ignore_eos=True,cache_prompt=False,return_tokens=True,stream=True)) as r:
      for line in r:
       if not line.startswith(b'data: ') or b'[DONE]' in line:continue
       z=json.loads(line[6:]);ids+=z.get('tokens',[]);out+=z.get('content','')
       if first==None and (out or ids):first=(clock()-t1)*1000
       if z.get('stop'):last=z
     times=last['timings']
     result['rows'].append(dict(tps=times['predicted_per_second'],tokens=ids,output=out,prompt_ids=prompt_ids,first_ms=first,timings=times,wall_ms=(clock()-t1)*1000))
     if label.startswith('chonk'):
      try:result['rows'][-1]['stats']=json.load(http.urlopen(url+'/chonk_stats',timeout=3))
      except Exception:pass
   for r in result['rows']:
    print(name,round(r['tps'],2),round(r['first_ms'],1),len(r['tokens']),r['tokens'][:10],r.get('hits'),flush=True)
    if len(r['tokens'])!=n:raise ValueError('incomplete tokens')
  finally:
   if proc.poll()==None:
    proc.terminate()
    try:proc.wait(10)
    except sp.TimeoutExpired:proc.kill();proc.wait()
   stop.set();th.join()
   result['low_memory_stop']=low.is_set();result['gpu']=samples;result['elapsed']=clock()-t
   (RESULTS/(name+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 for label in sys.argv[4:]:
  try:run(label,int(sys.argv[2]),int(sys.argv[3]),sys.argv[1]+label)
  except Exception:traceback.print_exc()
