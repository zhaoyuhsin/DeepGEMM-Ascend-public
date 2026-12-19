import os,json,sys,subprocess as sp,time,concurrent.futures,re
folder,device=sys.argv[1:3]
ports=[(1,p) for p in [0,1,2,3,5,6]]+[(0,1),(0,2)]
def call(op,address):
 return sp.run((['docker','exec',os.environ['BENCH_CONTAINER']] if os.environ.get('BENCH_CONTAINER') else [])+[op,address],stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode
def read(p):
 d,n=p
 cmd=['hccn_tool','-g','-stat','-i',device,'-u',str(d),'-p',str(n)]
 t=time.time_ns();s=sp.check_output(cmd,timeout=10).decode()
 return [str(d)+'/'+str(n),dict(t=t,end=time.time_ns(),**{k:int(v) for k,v in re.findall(r'(?m)^([a-zA-Z0-9_]+):\s*(\d+)',s)})]
with concurrent.futures.ThreadPoolExecutor(8) as pool:
 for name in sys.argv[3:]:
  for stage in ('before','after'):
   file=folder+'/'+name+stage
   for i in range(1200):
    if call('stat',file)==0:break
    time.sleep(.1)
   else:raise RuntimeError(file)
   snap=dict(pool.map(read,ports))
   print(json.dumps(dict(id=name,stage=stage,ports=snap)),flush=True)
   assert call('touch',file+'.ok')==0
