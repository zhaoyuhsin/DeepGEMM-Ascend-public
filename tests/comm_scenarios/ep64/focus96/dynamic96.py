"""Dynamic BS96 benchmark. No route table or per-expert size is passed to the kernel."""
import argparse,os,json,random,math,collections
from datetime import timedelta
from dispatch96 import H,SF,SRC,pair,routes
CAP=6144
FINAL=4*1024**2
IN=2*1024**2
# mode, pipeline slots, phase, push depth, endpoint, receiver
CASES={'pull3':(0,3,0,1,0,1),'pull8':(0,8,0,1,0,1),'pullrow':(0,8,0,1,0,2)}
for name,mode,lane in [('mte',1,0),('dual',2,0),('two',2,2),('six',2,1),('cross',3,0)]:
 for group,suffix in enumerate(['','g1','g2']):
  for k in (1,2):
   for rx,extra in [(0,'ub'),(1,''),(2,'row')]:
    CASES[f'{name}{k}{suffix}{extra}']=(mode,8,group,k,lane,rx)
for key,cfg in list(CASES.items()):
 if cfg[5]==1:CASES[key+'pf']=(*cfg[:5],3)
for k in (1,2):
 for name,mode,lane in [('mc',1,1),('xc',3,2),('wc',3,1)]:
  for rx,x in [(1,''),(3,'pf')]:CASES[name+str(k)+x]=(mode,8,0,k,lane,rx)
for name,mode,lane in [('mc',1,1),('cross',3,0),('xc',3,2),('wc',3,1)]:
 for g,threads in [(0,256),(1,64),(2,128)]:
  for rx,x in [(1,''),(3,'pf')]:
   if g and rx==3:continue
   for slots in (3,4,5,6,8):
    CASES[f'{name}_{threads}s{slots}{x}']=(mode,slots,g,2,lane,rx)
for slots in (3,4,5,6,8):
 CASES[f'p{slots}']=(0,slots,0,1,0,1)
 CASES[f'p{slots}late']=(0,slots,2,1,0,1)
 CASES[f'p{slots}step']=(0,slots,1,1,0,1)
DEPTH={}
for name,mode,lane in [('M',1,1),('U',3,0),('N',3,2),('W',3,1)]:
 for g,order in enumerate(['flat','near','far']):
  for depth in (1,2,3,4):
   for slots in (3,4,6,8):
    case=f'{name}{order}{depth}s{slots}'
    CASES[case]=(mode,slots,g,2,lane,3)
    DEPTH[case]=depth
GROW={}
for name,mode,lane in [('U',3,0),('M',1,1),('N',3,2),('W',3,1)]:
 for first in range(2,6):
  for slots in (3,4):
   key=f'{name}s{slots}e{first}'
   CASES[key]=(mode,slots,0,2,lane,3)
   GROW[key]=first
SOFT={}
for name,mode,lane in [('U',3,0),('M',1,1),('N',3,2),('W',3,1)]:
 for first in (6,7,8):
  key=f'{name}s3e{first}'
  CASES[key]=(mode,3,2,2,lane,3)
  GROW[key]=first
 for done in (2,3,4,5):
  key=f'{name}ready{done}'
  CASES[key]=(mode,3,1,2,lane,3)
  SOFT[key]=done
CASES.update(only0=(0,3,0,2,0,1),only01=(0,3,0,2,2,1),gate0=(0,3,0,2,1,1))
def inputs(route):
 rng=random.Random(580912)
 a=[]
 for s in range(64):
  if route=='balanced':r=routes(s)
  elif route=='shuffled':
   perm=list(range(576));rng.shuffle(perm)
   r=[perm[x] for x in routes(s)]
   tokens=[r[i:i+8] for i in range(0,768,8)];rng.shuffle(tokens)
   for t in tokens:rng.shuffle(t)
   r=sum(tokens,[])
  else:
   r=[]
   for t in range(96):
    if route=='skew' and rng.random()<.65:
     hot=rng.sample(range(0,576,9),3)
     token=hot+rng.sample([i for i in range(576) if i%9],5);rng.shuffle(token)
    else:token=rng.sample(range(576),8)
    r+=token
  a.append(r)
 return a
def reference(a,rank):
 slots=[[[] for _ in range(64)] for _ in range(9)]
 for s,assign in enumerate(a):
  for j,x in enumerate(assign):
   if x//9==rank:slots[x%9][s].append(j)
 inc=[];ix=[];prefix=[];over=[];control=[]
 for e,by_src in enumerate(slots):
  n=0
  for s,indices in enumerate(by_src):
   word=-(1<<63)+(len(indices)<<48)
   control.append(word+((indices[0]<<32)+0x3d000000+indices[0] if indices else 0))
   for k,j in enumerate(indices):
    if k>=2:over.append(((e*64+s)*96+k,word+(j<<32)+0x3d000000+j))
    ix.append(e*CAP+n);n+=1;inc.append((e,s,j//8))
   prefix.append(n)
 return inc,ix,prefix,control,over
def check():
 for route in ('balanced','shuffled','uniform','skew'):
  a=inputs(route)
  assert all(len(set(r[i:i+8]))==8 for r in a for i in range(0,768,8))
  refs=[reference(a,s) for s in range(64)]
  assert sum(len(x[0]) for x in refs)==64*768
  counts=collections.Counter((w>>48)&32767 for r in refs for w in r[3])
  assert all(len(set(r[1]))==len(r[1]) and max(r[1])<9*CAP for r in refs)
  print(route,sorted(counts.items()))
def decode(t,z,skew,rank,info):
 us=lambda v:round((v-z)/1000,3) if v else None
 q=t[1::2];tx=[t[2*i][0] for i in range(9,25)]
 def xt(i,fn=max):return us(fn((r[i] for r in tx if r[i]),default=0))
 ready=[us(t[2*i][0][3]) for i in range(9)]
 meta=[us(t[2*i][0][2]) for i in range(9)]
 start=us(min(x[0][0] for x in t))
 first=[us(min((o[e][2] for o in q if o[e][7]),default=0)) for e in range(9)]
 sub=[us(max(o[e][6] for o in q)) for e in range(9)]
 rows=[sum(o[e][7] for o in q) for e in range(9)]
 return dict(rank=rank,start=start,skew=skew/1000,bucket=us(max(o[0][1] for o in t[::2])),
   ready=ready,meta=meta,first=first,sub=sub,rows=rows,end=max(ready),cross=info,
   pf=sum(o[0][10] for o in q),push=sum(o[0][8] for o in q),sent=sum(r[8] for r in tx),wqe=sum(r[9] for r in tx),
   init=xt(3),tx=xt(4,min),db=xt(5,min),db_end=xt(6),drain=xt(7),
   need12=max(v-12*i for i,v in enumerate(ready)),need10=max(v-10*i for i,v in enumerate(ready)))
def summary(samples):
 flat=sum(samples,[])
 def maxima(k):return pair([max(x[k] for x in s) for s in samples])
 def per(k):return [pair([x[k][i] for x in flat]) for i in range(9)]
 return dict(rounds=len(samples),ready=per('ready'),meta=per('meta'),sub=per('sub'),
  ready_max64=[pair([max(x['ready'][i] for x in s) for s in samples]) for i in range(9)],
  all_ready=maxima('end'),need12=maxima('need12'),need10=maxima('need10'),
  rank_bw=pair([x['cross']*(H+SF)/1000/x['end'] for x in flat]),
  slowest_bw=pair([sum(x['cross'] for x in s)*(H+SF)/64000/max(x['end'] for x in s) for s in samples]))
def worker(local,node,args):
 import torch, torch_npu
 import torch.distributed as dist
 from build import load_backend,allocate_buffer
 from clock_align import ClockAlign
 rank=8*node+local
 os.environ.update(WORLD_SIZE='64',RANK=str(rank),LOCAL_RANK=str(local),LOCAL_WORLD_SIZE='8')
 torch.set_num_threads(1);torch.npu.set_device(local)
 torch.npu.config.allow_internal_format=False
 dev=torch.device('npu',local)
 dist.init_process_group('hccl',timeout=timedelta(minutes=4))
 group=dist.group.WORLD
 try:
  init=torch.ones(1,dtype=torch.int32,device=dev);dist.all_reduce(init)
  assert init.item()==64
  engine=load_backend()
  handle=allocate_buffer(rank,64,group._get_backend(dev).get_hccl_comm_name(rank),400*1024**2)
  trace=torch.zeros((64,9,12),device=dev,dtype=torch.int64)
  engine._dynamic96(handle,trace,0,3,0,1,0,0,0)
  channels=None
  if any(CASES[k][0] >=2 for k in args.cases):
   channels=engine._prepare_comm_scenario(handle,[s//8 for s in range(64)],0,0)
  align=ClockAlign(group,args.lead_us)
  b=handle.buffer
  a=inputs(args.route)
  b[:768*4].view(torch.int32).copy_(torch.tensor(a[rank],dtype=torch.int32))
  b[4096:4096+768*4].view(torch.int32).copy_(torch.arange(768,dtype=torch.int32)+0x3d000000)
  inc,ix,pref,ctrl,ov=reference(a,rank)
  counts=pref[63::64]
  cross=sum(s//8!=rank//8 for e,s,t in inc)
  def idx(x):return torch.tensor(x,dtype=torch.int64,device=dev)
  take=idx(ix);extra_idx=idx([k for k,x in ov]);extra_val=idx([x for k,x in ov])
  extra1=[0]*(64*16)
  for s,r in enumerate(a):
   for e in range(9):
    js=[j for j,v in enumerate(r) if v==rank*9+e]
    if len(js)>1:extra1[s*16+e]=-(1<<63)+(len(js)<<48)+(js[1]<<32)+0x3d000000+js[1]
  ref1=idx(extra1)
  expected_pref=torch.tensor(pref,device=dev,dtype=torch.int32).reshape(9,64)
  control=idx(ctrl).reshape(9,64)
  import numpy as np
  def make(ids):
   a=np.array(ids,dtype=np.int32)
   col=np.arange(H+SF,dtype=np.int32)[None,:]
   out=((a[:,0:1]*31+a[:,1:2]*17+col*13+col//97)%119).astype(np.int8)
   for j in (0,H):out[:,j:j+2]=a  # unique source + token, independently in each plane
   return torch.from_numpy(out).to(dev)
  ref=make([(s,t) for e,s,t in inc])
  original=make([(rank,t) for t in range(96)])
  def planes(off,n):
   return b[off:off+n*H].view(n,H),b[off+n*H:off+n*(H+SF)].view(n,SF)
  data,scale=planes(SRC,96)
  out,osf=planes(FINAL,9*CAP)
  epoch=0
  if local==0:print('ready',rank,counts,flush=True)
  for case in args.cases:
   cfg=CASES[case];mode,_,_,pack,_,rx=cfg
   window=args.window
   if case in SOFT:window=SOFT[case]-1
   elif case in GROW:window=GROW[case]-(5 if GROW[case]>=6 else 1)
   elif case in DEPTH:window=4+DEPTH[case]
   elif rx==3 and (mode==3 or (mode==1 and cfg[4]==1)):assert window==9
   samples=[]
   mixed=mode==3 or (mode==1 and cfg[4]==1)
   ns=collections.Counter(x//9 for x in a[rank] if x%9==0)
   planned=sum(min(n,pack) for d,n in ns.items() if mode and (not mixed or rank//32!=d//32))
   expected_wqe=sum(min(n,pack) for d,n in ns.items() if mode>=2 and rank//8!=d//8 and (not mixed or rank//32!=d//32))
   pushed=sum(min(pack,(w>>48)&32767) for s,w in enumerate(ctrl[:64]) if mode and (not mixed or rank//32!=s//32))
   for it in range(-args.warmup,args.rounds):
    epoch+=1
    # Reset outside timing. No byte is 0x7f. Alternate epoch sign to expose stale payloads.
    mask=-128 if epoch%2 else 0
    value=original.bitwise_xor(mask);expected=ref.bitwise_xor(mask)
    data.copy_(value[:,:H]);scale.copy_(value[:,H:])
    b[8192:573440].zero_()
    b[IN:IN+128*(H+SF)].fill_(127)
    for e,n in enumerate(counts):
     out[e*CAP:e*CAP+n].fill_(127);osf[e*CAP:e*CAP+n].fill_(127)
    trace.zero_()
    torch.npu.synchronize();dist.barrier(group)
    # All ranks get the same failed-rank set before any traffic is issued.
    # Retry only pre-launch calibration. Never rerun a submitted dispatch here.
    for calibration_retry in range(5):
     submitted=False
     try:
      with align.launch(case) as (al,release):
       release()
       submitted=True
       engine._dynamic96(handle,trace,*cfg[:5],window,rx)
      break
     except RuntimeError as exc:
      if submitted or 'clock calibration failed on ranks' not in str(exc) or calibration_retry==4:raise
      if rank==0:print('retry calibration',case,it,calibration_retry+1,flush=True)
    p=b[24576:24576+9*64*4].view(torch.int32).view(9,64)
    c=b[8192:16384].view(torch.int64).view(64,16)[:,:9].T
    x=b[131072:573440].view(torch.int64).index_select(0,extra_idx) if ov else extra_val
    bad=(c!=control).sum()+(p!=expected_pref).sum()+(b[16384:24576].view(torch.int64)!=ref1).sum()
    if ov:bad+=(x!=extra_val).sum()
    bad+=(out.index_select(0,take)!=expected[:,:H]).sum()+(osf.index_select(0,take)!=expected[:,H:]).sum()
    mismatches=int(bad.item())
    local_result=decode(trace.cpu().tolist(),al['reference_cycle']-al['offset_cycles'],al['release_skew_cycles'],rank,cross)
    local_result['valid']=not mismatches and local_result['rows']==counts and local_result['sent']==planned and local_result['wqe']==expected_wqe and local_result['push']==pushed
    # Fixed-size gather avoids per-round Python object collectives and Gloo.
    stats=torch.tensor([int(local_result['valid']),mismatches,al['reference_cycle']-al['offset_cycles'],al['release_skew_cycles'],cross],dtype=torch.int64,device=dev)
    all_stats=torch.empty(64*5,dtype=stats.dtype,device=dev)
    dist.all_gather_into_tensor(all_stats,stats)
    ss=all_stats.cpu().view(64,5).tolist()
    if not all(x[0] for x in ss):
     if not local_result['valid']:print('invalid',rank,case,local_result,flush=True)
     raise RuntimeError(f'{case} validation error: '+repr([(i,x[1]) for i,x in enumerate(ss) if not x[0]]))
    if it<0:continue
    records=torch.empty(64*trace.numel(),dtype=trace.dtype,device=dev)
    dist.all_gather_into_tensor(records,trace.view(-1))
    if rank==0:
     sample=[decode(raw,ss[i][2],ss[i][3],i,ss[i][4])
             for i,raw in enumerate(records.cpu().view(64,64,9,12).tolist())]
     samples.append(sample)
     with open(args.output,'a') as f:f.write(json.dumps(dict(case=case,it=it,rank=sample,calibration_retries=calibration_retry),separators=(',',':'))+'\n')
   if rank==0:
    s=dict(case=case,config=cfg,window=9 if mixed and rx==3 else window,depth=DEPTH.get(case,4) if rx==3 else 0,grow=GROW.get(case),watermark=SOFT.get(case),channels=channels,**summary(samples))
    with open(args.output,'a') as f:f.write(json.dumps(s)+'\n')
    print('PASS',case,s['all_ready'],s['slowest_bw'],flush=True)
 finally:dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--self-test',action='store_true');p.add_argument('--plan',action='store_true')
 p.add_argument('--node',type=int,default=0,choices=range(8));p.add_argument('--output',default='dispatch96.jsonl')
 p.add_argument('--rounds',type=int,default=100);p.add_argument('--warmup',type=int,default=10)
 p.add_argument('--lead-us',type=int,default=70000);p.add_argument('--full',action='store_true')
 p.add_argument('--window',type=int,default=9,choices=range(1,10))
 p.add_argument('--cases',nargs='+',choices=CASES,default=["pull3"])
 p.add_argument('--route',choices=['shuffled','balanced','uniform','skew'],default='shuffled')
 a=p.parse_args()
 if a.self_test:check()
 elif a.plan:print(json.dumps({k:CASES[k] for k in a.cases},indent=2))
 else:
  assert a.rounds>0 and a.warmup>=0
  import torch.multiprocessing as mp
  mp.spawn(worker,args=(a.node,a),nprocs=8)
