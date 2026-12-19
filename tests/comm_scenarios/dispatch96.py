"""PR50 isolated EP64 GLM5.5 BS96, H7168, TopK8, 576 experts, 9 local blocks.
Python requires no device dependencies for --plan or --self-test.
"""
import argparse, os, sys, json, statistics, math, collections, time
from pathlib import Path
from datetime import timedelta
# transport 0=MTE read 1=MTE write 2=URMA read 3=URMA write
# 4=MTE + 2-port read 5=G2 push. group 1=G1 first 2=G2 first.
# lane 0=rank-staggered native, 1=six-only, 2=two-only
CASES={
 'pull3':(0,3,0,1,0),'pull8':(0,8,0,1,0),'pull8g':(0,8,1,1,0),
 'push3':(1,3,0,1,0),'push8':(1,8,0,1,0),'push8g':(1,8,1,1,0),
 'read1':(2,3,0,1,0),'read2':(2,3,0,2,0),'read2g':(2,3,1,2,0),
 'write1':(3,3,0,1,0),'write2':(3,3,0,2,0),'write2g':(3,3,1,2,0),
 'read2port':(2,3,0,1,2),'write2port':(3,3,0,1,2),
 'mixed':(4,3,0,1,2),'g2push':(5,3,2,1,0)}
FIRST16=list(CASES)
CASES.update({k:(m,8,0,1,0) for k,m in [('p0',6),('p1',7),('p2',8),('p3',9),('p4',10),('p34',11),('p1ctrl',12),('p24',13)]})
CASES['p24s3']=(13,3,0,1,0)
CASES['p24s4']=(13,4,0,1,0)
for slots in (3,4,6,8):
 for w in (2,3,4,9):
  CASES[f'pull{slots}w{w}']=(0,slots,0,1,0)
# Split mode reuses the group argument as the number of e0 consumers (0 = serial).
for name,m,lane in [('mte',14,0),('dual',15,0),('two',16,2),('two_pre',17,2),
                    ('cross',18,2),('dual_pre',19,0),('cross_pre',20,2),('dual_fast',22,0),('two_fast',23,2),('cross_fast',24,2)]:
 for nr in (0,8,12,16,20,24,28):
  CASES[f'{name}_{nr}']=(m,8,nr,1,lane)
H,SF,SRC,OUT,BOX=7168,224,1000000,2000000,8000000
CROSS=672*(H+SF)
def routes(rank):
 return [((96*rank*8+i)%64)*9+((96*rank*8+i)//64)%9 for i in range(768)]
def incoming(rank):
 return [(e,s,j*8+rank//8) for e in range(9) for s in range(64) for j in range(12) if (s*12+j)%9==e]
def phys(t,pack):
 return t if pack==1 else (t*2 if t<24 else (t-72)*2+1 if t>=72 else t+24)
def check():
 for rank in range(64):
  inc=incoming(rank)
  assert len(inc)==768 and sum(s//8!=rank//8 for e,s,t in inc)==672
  assert collections.Counter(e for e,s,t in inc)=={e:85+int(e<3) for e in range(9)}
  out=routes(rank)
  assert len(set(out))==576 and max(collections.Counter(out).values())==2
  for pk in (1,2):
   assert sorted(phys(t,pk) for t in range(96))==list(range(96))
  for e in range(9):
   rows=[(s,t) for ee,s,t in inc if ee==e]
   for s in range(64):
    ids=[t for src,t in rows if src==s]
    assert ids==[t for t in range(96) if routes_cache[s][8*t+rank%8]==rank*9+e]
    if len(ids)>1:assert ids[1]-ids[0]==72 and phys(ids[1],2)==phys(ids[0],2)+1
   n=len(rows)
   assert sorted(j*(3 if n==86 else 2)%n for j in range(n))==list(range(n))
  for group in range(3):
   assert sorted((c*2+j if not group else c+32*((rank//32)^j^(group==2))) for c in range(32) for j in range(2))==list(range(64))
 assert BOX+1152*(H+SF)<16*1024**2 and SRC+96*(H+SF)<=OUT and OUT+768*(H+SF)<=BOX
 print('PASS. 64 ranks, 49,152 routes, 43,008 cross-host rows, two-slot pairing, owner coverage, all phases.')
routes_cache=[routes(i) for i in range(64)]
def pct(v,q):
 v=sorted(v);i=(len(v)-1)*q;l=int(i)
 return round(v[l]+(v[math.ceil(i)]-v[l])*(i-l),4)
def pair(v):return [pct(v,q) for q in (.5,.95)]
def summary(samples):
 flat=[r for sample in samples for r in sample]
 def maxima(key):return pair([max(r[key] for r in sample) for sample in samples])
 def per_e(k):return [pair([x[k][i] for x in flat]) for i in range(9)]
 assert all(len(s)==64 for s in samples)
 return dict(rounds=len(samples),ready=per_e('ready'),ready_max64=[pair([max(x['ready'][i] for x in s) for s in samples]) for i in range(9)],
             metadata=per_e('meta'),first=per_e('first'),last=per_e('last'),submit=per_e('submit'),
             all_ready=maxima('end'),rank_bw=pair([CROSS/1000/x['span'] for x in flat]),
             slowest_bw=pair([CROSS/1000/max(x['span'] for x in s) for s in samples]),
             end_to_end_bw=pair([CROSS/1000/max(x['end'] for x in s) for s in samples]),
             max_skew=max(x['skew'] for x in flat),wqe_range=[min(x['wqes'] for x in flat),max(x['wqes'] for x in flat)])
def decode(trace,al,errors,mode,probe,rank=0,split=0):
 z=al['reference_cycle']-al['offset_cycles']
 def us(t):return round((t-z)/1000,3)
 rec=trace[1::2]
 def col(k,f=max):return [us(f(o[e][k] for o in rec if o[e][7] or mode<14)) for e in range(9)]
 meta=[us(trace[2*i][0][2]) for i in range(9)]
 ready=[us(trace[2*i][0][3]) for i in range(9)]
 first=col(2,min);last=col(3)
 counts=[sum(o[e][7] for o in rec) for e in range(9)]
 ntx=sum(t[8] for o in rec for t in o)
 wqes=sum(t[9] for o in rec for t in o)
 expected_tx=64*(1+(rank%3==0)) if mode in (10,11,13) else (768 if mode>=6 else {1:768,3:768,5:384}.get(mode,0))
 extra={}
 if mode>=14:
  tx=[trace[i*2][0] for i in range(9,25)]
  ntx=sum(t[8] for t in tx);wqes=sum(t[9] for t in tx)
  half=mode in (18,20,24)
  expected_tx=(32 if half else 64)*(1+(rank%3==0))
  expected_wqes=(0 if mode==14 else (32 if half else 56))*(1+(rank%3==0))
  nr=[sum(bool(t[e][7]) for t in rec) for e in range(9)]
  valid=nr==(([split,32-split] if split else [32,32])+[32]*7) and wqes==expected_wqes
  db=[t[6] for t in tx if t[6]]
  valid=valid and len(db)==(16 if mode!=14 else 0)
  for t in tx:
   valid=valid and 0<t[2]<=t[3]<=t[4]<=t[5]<=t[7] and (not t[9] or t[5]<=t[6]<=t[7])
  extra=dict(first_rx=first[0],init=max(t[3]-t[2] for t in tx)/1000,
      first_post=us(min(t[4] for t in tx)),last_built=us(max(t[5] for t in tx)),
      db_first=us(min(db)) if db else None,db_last=us(max(db)) if db else None,
      tx_done=us(max(t[7] for t in tx)),nrx=nr[0],wqes_per_sender=[t[9] for t in tx])
  first[0]=extra['first_post']
 else:valid=(wqes>0)==(mode in (2,3,4))
 valid=valid and counts==[86]*3+[85]*6 and ntx==expected_tx
 valid=valid and all(0<meta[i]<=ready[i] and 0<first[i]<=last[i]<=ready[i] for i in range(9))
 x=dict(meta=meta,ready=ready,first=first,last=last,submit=col(6),end=max(ready),span=round(max(ready)-min(first),3),
        skew=al['release_skew_cycles']/1000,wqes=wqes,sent=ntx,errors=errors,valid=bool(valid and errors==0))
 if extra:x['split']=extra
 if probe:x.update(drain_read=col(4),drain_store=col(5),drain_atomic=col(10))
 if not probe:
  # Report same-owner intervals, not differences of extrema across owners.
  o=[a[0] for a in rec if a[0][7] or mode<14]
  x['e0diag']=dict(scatter=us(trace[0][0][1]),scan=(trace[0][0][2]-trace[0][0][1])/1000,
      tx_last=us(max(t[4] for t in o)),rx_first=us(min(t[1] for t in o)),
      max_wait=max(t[1]-t[5] for t in o)/1000,max_route=max(t[10] for t in o)/1000,
      max_check=max(t[11] for t in o)/1000,early_first=us(min(t[4] for t in o)),
      early_finish=us(min(t[5] for t in o)),early_count=sum(t[5]<trace[0][0][2] for t in o))
  if mode>=14:
   x['e0diag']['tx_last']=extra['last_built']
   for key in ('early_count','early_first','early_finish'):del x['e0diag'][key]
 return x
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
  handle=allocate_buffer(rank,64,group._get_backend(dev).get_hccl_comm_name(rank),16*1024**2)
  trace=torch.zeros((64,9,12),device=dev,dtype=torch.int64)
  engine._dispatch96(handle,trace,0,3,0,1,0,0,0)
  channels=None
  if any(CASES[k][0] in (2,3,4) or CASES[k][0]>=15 for k in args.cases):
   channels=engine._prepare_comm_scenario(handle,[s//8 for s in range(64)],0,0)
  align=ClockAlign(group,args.lead_us)
  b=handle.buffer
  b[:768*4].view(torch.int32).copy_(torch.tensor(routes(rank),dtype=torch.int32))
  b[4096:4096+768*4].view(torch.int32).copy_(torch.arange(768,dtype=torch.int32)+0x3d000000)
  inc=incoming(rank)
  # Source and reference are independent of the kernel's route planning.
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
  out,osf=planes(OUT,768)
  if local==0:print('initialized',rank,channels,flush=True)
  # Independent reference for the control-plane record, including the weight bits.
  ref_route=[[(0,0) for s in range(64)] for e in range(9)]
  for e,s,t in inc:
   count=sum(1 for ee,ss,tt in inc if (ee,ss)==(e,s))
   j=8*t+rank%8
   v=-(1<<63)+(count<<48)+(j<<32)+0x3d000000+j
   a,z=ref_route[e][s]
   ref_route[e][s]=(v,0) if not a else (a,v)
  control=torch.tensor(ref_route,dtype=torch.int64,device=dev)
  missing=control[:,:,1]==0
  extra=torch.where(missing,0,control[:,:,1]-(2<<48))
  localplan=[]
  for e in range(9):
   row=[]
   for dst in range(64):
    js=[i for i,v in enumerate(routes_cache[rank]) if v==dst*9+e]
    row.append(-(1<<63)+(len(js)<<48)+(js[0]<<32)+0x3d000000+js[0])
   localplan.append(row)
  local_expected=torch.tensor(localplan,dtype=torch.int64,device=dev)
  epoch=0
  for case in args.cases:
   cfg=CASES[case];mode,_,_,pack,_=cfg
   window=int(case.split('w')[-1]) if case.startswith('pull') and 'w' in case else args.window
   ix=torch.tensor(sorted(range(96),key=lambda i:phys(i,pack)),device=dev,dtype=torch.long)
   source=original.index_select(0,ix)
   prefix_expected=torch.tensor([[sum(1 for ee,src,_ in inc if ee==e and src<=s) for s in range(64)] for e in range(9)],dtype=torch.int32,device=dev)
   packed_e=9 if mode==8 else 1
   cross=mode in (18,20,24)
   ctrl_expected=control[:packed_e].clone()
   expected_planes=[control[:,:,0].clone(),extra.clone()]
   if cross:
    lo=32*(rank//32)
    ctrl_expected[0,lo:lo+32]=0
    for a in expected_planes:a[0,32-lo:64-lo]=0
   samples=[]
   for it in range(-args.warmup,args.rounds):
    epoch+=1
    # Reset outside timing. No byte is 0x7f. Alternate epoch sign to expose stale payloads.
    mask=-128 if epoch%2 else 0
    value=source.bitwise_xor(mask);expected=ref.bitwise_xor(mask)
    data.copy_(value[:,:H]);scale.copy_(value[:,H:])
    b[8192:102400].zero_()
    b[OUT:OUT+768*(H+SF)].fill_(127)
    if mode==8 or mode>=13:
     b[BOX:BOX+1152*7424].fill_(127)
     foot=b[BOX:BOX+1152*7424].view(1152,7424)[:,H+SF:].view(torch.int64)
     foot.zero_()
    elif mode in (1,3,5,6,7,10,12):b[BOX:BOX+1152*(H+SF)].fill_(127)
    if mode in (17,19,20):
     # Queue-specific snapshot on this rank after the preceding drain.
     engine._dispatch96(handle,trace,21,8,0,1,cfg[4],9,0)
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
       engine._dispatch96(handle,trace,*cfg,window,int(args.full))
      break
     except RuntimeError as exc:
      if submitted or 'clock calibration failed on ranks' not in str(exc) or calibration_retry==4:raise
      if rank==0:print('retry calibration',case,it,calibration_retry+1,flush=True)
    mismatches=int(((out!=expected[:,:H]).sum()+(osf!=expected[:,H:]).sum()).item())
    first_dynamic=9 if mode==9 else 1 if mode==11 else 0
    pref=b[24576:24576+9*64*4].view(torch.int32).view(9,64)
    local_recv=b[53248:53248+9*64*8].view(torch.int64).view(9,64)
    bad=(local_recv!=local_expected).sum()+(pref[first_dynamic:]!=prefix_expected[first_dynamic:]).sum()
    if mode==8 or mode>=13:
     bad=bad+(foot[:,0].reshape(9,64,2)[:packed_e]!=ctrl_expected).sum()
     first_dynamic=0 if cross else packed_e
    if first_dynamic!=9:
     for off,expected_plane in zip((8192,16384),expected_planes):
      got=b[off:off+8192].view(torch.int64).view(64,16)[:,:9].T
      bad=bad+(got[first_dynamic:]!=expected_plane[first_dynamic:]).sum()
    mismatches+=int(bad.item())
    local_result=decode(trace.cpu().tolist(),al,mismatches,mode,args.full,rank,cfg[2])
    if mode in (2,3):local_result['valid'] &= local_result['wqes']==(1008 if pack==2 else 1344)
    # Fixed-size gather avoids per-round Python object collectives and Gloo.
    stats=torch.tensor([int(local_result['valid']),mismatches,al['reference_cycle']-al['offset_cycles'],al['release_skew_cycles']],dtype=torch.int64,device=dev)
    all_stats=torch.empty(64*4,dtype=stats.dtype,device=dev)
    dist.all_gather_into_tensor(all_stats,stats)
    ss=all_stats.cpu().view(64,4).tolist()
    if not all(x[0] for x in ss):
     if not local_result['valid']:print('invalid',rank,case,local_result,flush=True)
     raise RuntimeError(f'{case} validation error: '+repr([(i,x[1]) for i,x in enumerate(ss) if not x[0]]))
    if it<0:continue
    records=torch.empty(64*trace.numel(),dtype=trace.dtype,device=dev)
    dist.all_gather_into_tensor(records,trace.view(-1))
    if rank==0:
     sample=[decode(raw,dict(reference_cycle=ss[i][2],offset_cycles=0,release_skew_cycles=ss[i][3]),0,mode,args.full,i,cfg[2])
             for i,raw in enumerate(records.cpu().view(64,64,9,12).tolist())]
     samples.append(sample)
     with open(args.output,'a') as f:f.write(json.dumps(dict(case=case,it=it,rank=sample,calibration_retries=calibration_retry),separators=(',',':'))+'\n')
   if rank==0:
    s=dict(case=case,config=cfg,window=window,full=args.full,channels=channels,**summary(samples))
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
 p.add_argument('--cases',nargs='+',choices=CASES,default=FIRST16)
 a=p.parse_args()
 if a.self_test:check()
 elif a.plan:print(json.dumps({k:CASES[k] for k in a.cases},indent=2))
 else:
  assert a.rounds>0 and a.warmup>=0
  import torch.multiprocessing as mp
  mp.spawn(worker,args=(a.node,a),nprocs=8)
