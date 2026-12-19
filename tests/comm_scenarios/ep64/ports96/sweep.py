import os,json,sys,time,argparse,math
from datetime import timedelta
from pathlib import Path
from matrix import CASES
def edges(t,n):
 def peer(s,i):
  if t=='fan64':return ((s//8+1+i%7)%8)*8+(s%8+i//7)%8
  if t=='perm64':return (s+24)%64
  a,b={'local':(1,1),'board':(0,1),'pair':(58,16),'other_half':(10,16),'pair_reverse':(16,58)}[t]
  return b if s==a else 64
 return [[peer(s,i) for i in range(n)] for s in range(64)]
def worker(local,args):
 import torch,torch_npu,torch.distributed as dist,numpy as np
 from build import load_backend,allocate_buffer
 from clock_align import ClockAlign
 rank=8*args.node+local
 os.environ.update(WORLD_SIZE='64',RANK=str(rank),LOCAL_RANK=str(local),LOCAL_WORLD_SIZE='8')
 torch.set_num_threads(1);torch.npu.set_device(local);torch.npu.config.allow_internal_format=False
 dev=torch.device('npu',local)
 dist.init_process_group('hccl',timeout=timedelta(minutes=4))
 group=dist.group.WORLD
 try:
  init=torch.ones(1,dtype=torch.int32,device=dev);dist.all_reduce(init);assert init.item()==64
  engine=load_backend()
  handle=allocate_buffer(rank,64,group._get_backend(dev).get_hccl_comm_name(rank),400*1024**2)
  tr=torch.zeros(64*9*12,device=dev,dtype=torch.int64)
  engine._dynamic96(handle,tr,0,3,0,1,0,0,0)
  engine._prepare_comm_scenario(handle,[s//8 for s in range(64)],0,0)
  align=ClockAlign(group,120000);b=handle.buffer
  def gather(x):
   y=torch.empty(64*x.numel(),device=dev,dtype=x.dtype)
   dist.all_gather_into_tensor(y,x.contiguous().view(-1))
   return y
  for index,case in enumerate(CASES):
   if not any(case['id'].startswith(x) for x in args.batches):continue
   if args.smoke and case.get('batch') not in ('B0','B2') and case['bytes_per_aiv'] not in (512,131072):continue
   n=case['aiv'];size=case['bytes_per_aiv'];path=case['path']
   mode=['MTE2','MTE3','URMA_READ','URMA_WRITE'].index(path)
   wr=mode%2;split=int(case['layout']!='contiguous')
   edge=np.asarray(edges(case['topology'],n));src,cores=np.where(edge<64);dst=edge[src,cores]
   incoming=np.full((64,n),64);incoming[dst,cores]=src
   assert (incoming<64).sum()==len(src)
   reps=(max(4,min(16,524288//size)) if case['mode']=='stream' else 1)
   step=reps*size;period=200000 if step<=16384 else (600000 if step<=131072 else 1600000)
   rounds=3 if args.smoke else case['rounds'];warmup=2 if args.smoke else case['warmup']
   total=rounds+warmup
   maxr=min(64,188*1024**2//(step*n));nchunks=math.ceil(total/maxr)
   per=math.ceil(total/nchunks);iteration=0
   if rank==0:print('BEGIN',case['id'],path,n,size,flush=True)
   def mark(pos):
    if rank in (16,58):
     path=Path(args.output).parent/(case['id']+pos)
     path.touch()
     for poll in range(4000):
      if path.with_suffix('.ok').exists():break
      time.sleep(.02)
     else:raise RuntimeError('port reader timeout')
    dist.barrier()
   mark('before')
   for j in range(nchunks):
    num=min(per,total-iteration);amt=num*n*step
    assert 0<num<=64 and amt<=188*1024**2 and step%32==0
    prows=incoming[rank] if wr else edge[rank]
    # Source word encodes rank, epoch, owner and position. Distinct poisoned destination.
    seq=(np.arange(amt//4,dtype=np.int32).reshape(num,n,-1)+index*34571+iteration*18727)&0xffffff
    v=seq+((rank+1)<<24)
    expected=seq+np.where(prows<64,(prows+1)<<24,0).astype(np.int32)[None,:,None]
    expected[:,prows>=64,:]=0x7f7f7f7f
    b[1048576:1048576+amt].view(torch.int32).copy_(torch.from_numpy(v.ravel()))
    target=b[201326592:201326592+amt];target.fill_(127)
    b[:262144].zero_()
    cfg=[0,n,size,num,period,reps,split]+[0]*9+edge[rank].tolist()+[64]*(32-n)+(incoming[rank]!=64).astype(int).tolist()
    tr[:len(cfg)].copy_(torch.tensor(cfg,dtype=torch.int64))
    ref=torch.from_numpy(expected.ravel()).to(dev);del expected,v,seq
    torch.npu.synchronize();dist.barrier()
    for attempt in range(6):
     sent=False
     try:
      align.sweep_trace=tr
      with align.launch(case['id']) as (al,release):
       release();sent=True;engine._dynamic96(handle,tr,mode,3,0,1,args.lane,9,0)
      break
     except RuntimeError as ex:
      if attempt==5:raise
      if sent and 'missed clock-align deadline' in str(ex):
       if rank==0:print('DROP',case['id'],j,attempt,str(ex),flush=True)
       torch.npu.synchronize();dist.barrier();target.fill_(127);b[:262144].zero_();torch.npu.synchronize();dist.barrier()
      elif sent or 'clock calibration failed' not in str(ex): raise
    torch.npu.synchronize();dist.barrier()
    bad=int((target.view(torch.int32)!=ref).sum().item());del ref
    z=al['reference_cycle']-al['offset_cycles']+200000
    status=gather(torch.tensor([bad,z,al['error_bound_cycles'],al['release_skew_cycles']],device=dev,dtype=torch.int64)).cpu().numpy().reshape(64,4)
    assert not status[:,0].sum(),(case['id'],status[:,0])
    raw=gather(b[:262144].view(torch.int64).view(32,2,64,8)[:n,:,:num,:6])
    if rank==0:
     a=raw.cpu().numpy().reshape(64,n,2,num,6)
     tx=a[src,cores,1];rx=a[dst,cores,0];valid=tx[:,:,0]>0
     assert valid.all() and (tx[:,:,2]>=tx[:,:,0]).all()
     if wr:assert (rx[:,:,2]>0).all()
     start=tx[:,:,0]-status[src,1,None]
     stop=(rx[:,:,2]-status[dst,1,None] if wr else tx[:,:,2]-status[src,1,None])
     localend=tx[:,:,2]-status[src,1,None]
     gate=np.arange(num)*period
     def us(x):return (x/1000).round(4).tolist()
     def span(start,stop):return us(stop.max(axis=0)-start.min(axis=0))
     rc=len(src)//n
     stats=dict(id=case['id'],base=iteration,rounds=rounds,warm=warmup,valid=True,repeat=reps,period=period,
       span=span(start,stop),localspan=span(start,localend),launch=us(start.max(axis=0)-gate),
       skew=us(start.max(axis=0)-start.min(axis=0)),late=us(np.maximum(stop,localend).max(axis=0)-gate),
       err=int(max(status[:,2])),align=int(max(status[:,3])),
       owners=us(np.median(tx[:,:,2]-tx[:,:,0],axis=0)),init=us(np.median(tx[:,:,5]-tx[:,:,4],axis=0)),
       rankmax=us((stop.reshape(rc,n,num).max(axis=1)-start.reshape(rc,n,num).min(axis=1)).max(axis=0)))
     if mode==0 and reps==1:stats['read']=span(start,tx[:,:,1]-status[src,1,None])
     if wr:stats['observe']=us((rx[:,:,0]-status[dst,1,None]-gate).max(axis=0))
     if mode>=2:
      db=tx[:,:,3]-status[src,1,None]
      stats['cq']=span(db,localend);stats['prep']=span(start,db)
      if wr:stats['dbseen']=span(db,stop)
     with open(args.output,'a') as f:f.write(json.dumps(stats,separators=(',',':'))+'\n')
     np.savez_compressed(Path(args.output).parent/(case['id']+'-'+str(j)+'.npz'),tx=tx,rx=rx if wr else [],status=status,src=src,dst=dst,core=cores)
     print('PASS',case['id'],j,round(float(np.median(stats['span'])),3),max(stats['late']),flush=True)
    iteration+=num
   mark("after")
 finally:dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--node',type=int,required=True,choices=range(8));p.add_argument('--output',required=True);p.add_argument('--batches',nargs='+',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--lane',type=int,default=0)
 args=p.parse_args()
 if not any(c['id'].startswith(tuple(args.batches)) for c in CASES):p.error('no matching case IDs')
 Path(args.output).parent.mkdir(parents=True,exist_ok=True)
 import torch.multiprocessing as mp
 mp.spawn(worker,args=(args,),nprocs=8)
