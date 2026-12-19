"""Rebuild P0-P4 on-device results with the standard library only."""
from report96 import D,read,table,fmt,pair
import json,sys,zipfile
OUT=D/'results'
def emit(tags):
 lines=['# GLM5.5 BS96 · EP64 Balanced · Push 对照','',
 '每项为 P50 / P95，时刻相对设备对齐放行，单位 µs。除标注慢卡外，先保留每一轮每张卡的结果，再对全部卡样本统计。慢卡为每轮最晚一张卡。带宽以 GB/s/卡计。','',
 '每卡 768 行，跨机 672 行，每行 7168 B Token 和 224 B Scale，分子固定为 4,967,424 B。单卡窗口从首行发起到本卡最后专家就绪，跨卡窗口用全网最早首行到最迟就绪。Push 从发端准备首笔搬运算起，Pull 从本卡首笔取数准备算起。放行至全齐的有效带宽包含两者的启动和元数据。','',
 '## 各配置的实际改动','',
 '- pull3、pull8 与 push8 分别是本版的 3、8 槽 Pull 和 8 槽 Push。w4 表示最多允许领先四个专家。P 系列默认 8 槽，s3、s4 分别使用 3 和 4 槽。默认窗口 9，若有单独设置见数据表。',
 '- p0 保留独立控制写和 Count 前缀，去掉收端逐行读取 Route。p1ctrl 在 p0 基础上让每个核负责两个来源，对第一个来源的首行使用独立 UB。p1 将同一行的校验提前到等前缀之前，每卡共 32 行，可与前缀计算重叠。',
 '- p2 每行单次写 7424 B，含 7392 B 有效数据和填充至 32 B 的 8 B 包尾。第一行包尾取代单独 Count，第二行附自己的 Route。包尾只用于前缀和元数据，整行仍校验哨兵。',
 '- p3 使用固定 Balanced 路由公式直接写最终 Token 和 Scale 区，收端读最终地址校验，不等前缀。仍在本机生成发送计划。未向对端传递动态路由权重，属于固定布局上限实验。',
 '- p4 仅 e0 使用原始 Push，e1–e8 用 Pull。p34 仅 e0 用 p3 直写，e1–e8 用 Pull。p24 仅 e0 用 p2 合包，e1–e8 用 Pull。',
 '- 包含真实跨卡通信、接收校验及四分片进度观察，没有 GMM、SwiGLU、Combine 和权重流水。每轮在计时外初始化数据和收件区，对比所有输出字节、本地发送计划、动态前缀和动态路由记录。哨兵 0x7f 仅适用于本实验合成输入。','']
 result={}
 evidence=[]
 for tag in tags:
  f=OUT/(tag+'.jsonl')
  rows,cfg=read(f)
  evidence.extend([f,f.with_suffix('.config.json')])
  raw=[]
  for line in f.open():
   x=json.loads(line)
   if 'it' in x:
    raw.extend(x['rank'])
    continue
   row=next(r for r in rows if r['case']==x['case'])
   assert len(raw)==64*cfg['rounds']
   diag={k:pair([r['e0diag'][k] for r in raw]) for k in raw[0]['e0diag']}
   diag['posttail']=pair([r['ready'][0]-r['submit'][0] for r in raw])
   steps=[raw[i:i+64] for i in range(0,len(raw),64)]
   late=[sum(max(x['first'][0] for x in rs[i:i+8])>25 for rs in steps) for i in range(0,64,8)]
   normal=[rs for rs in steps if max(x['first'][0] for x in rs)<=25]
   row['sensitivity']=dict(late_by_node=late,n=len(normal),
       e0=pair([x['ready'][0] for rs in normal for x in rs]) if normal else None,
       all_ready=pair([max(x['end'] for x in rs) for rs in normal]) if normal else None)
   row['diag']=diag
   raw=[]
  result[tag]=dict(cfg=cfg,rows=rows)
  lines+=['## '+tag,'',f"每配置预热 {cfg['warmup']} 轮，采集 {cfg['rounds']} 轮。启动、结束全卡空闲 {cfg['free_start']} / {cfg['free_end']}。只在起止检查占用。预留 {cfg['lead_us']/1000:g} ms，计时从放行时刻开始。",'']
  if not all(cfg['nodes_ok']):lines+=[f"此批中断，仅列校验完整的组，另有 {cfg['excluded_partial_rounds']} 轮未归入统计。",'']
  lines+=table(['配置','窗口','e0','e0 慢卡','前四全齐','单卡全齐','慢卡全齐','单卡带宽','跨卡窗口带宽','放行至全齐带宽'],[[r['case'],str(r['window']),fmt(r['ready'][0]),fmt(r['ready_max64'][0])]+[fmt(r[k]) for k in ('e0_to_e3','per_rank_end','all_ready','rank_bw','global_bw','end_to_end_bw')] for r in rows])
  lines+=['','### e0 关键时刻与耗时','',
   '分桶结束为 e0 观察核自身的打点。扫描段包含两波等 Count、前缀扫描和同步。等前缀、Route 读取及检查取每卡 32 核中的最大累计时长，三者可能由不同核贡献。检查含校验、必要的流水排空和拷贝提交。p1ctrl 首条单独检查未进入检查计数。原子后段在本卡内计算最后一次进度提交到观察全部就绪的时间。各列有重叠，不能相加。','']
  tab=[]
  for r in rows:
   d=r['diag']; k=r['case'];direct=k in ('p3','p34')
   tab.append([k,fmt(d['scatter']), '—' if direct else fmt(d['scan']),'—' if direct else fmt(r['metadata'][0]),fmt(r['first'][0]), '—' if k.startswith('pull') else fmt(d['tx_last']), '—' if direct else fmt(d['max_wait']),fmt(d['max_route']), '—' if k=='p1ctrl' else fmt(d['max_check']),fmt(r['submit'][0]),fmt(d['posttail'])])
   print(k,fmt(r['ready'][0]),fmt(r['all_ready']),fmt(r['e0_to_e3']),fmt(r['rank_bw']),fmt(d['max_wait']),fmt(d['max_check']))
  lines+=table(['配置','分桶结束','扫描段','前缀发布前','首行发起','发端提交结束','等前缀','Route 读取','检查','末次原子提交','原子后段'],tab)
  for r in rows:
   if r['case']=='p1':
    d=r['diag']
    lines+=['',f"p1 最早开始校验 {fmt(d['early_first'])} µs，最早校验完 {fmt(d['early_finish'])} µs。在前缀打点前已完成首行检查的核数为 {fmt(d['early_count'])}，每卡共 32 核。"]
  lines+=['','### 首行晚发敏感性分析','',
     '只用于定位。主表保留全部有效轮次。每台统计其任一卡 e0 首行发起超过 25 µs 的轮数，同一轮可记在多台。参照列只看 64 卡首行均未超过 25 µs 的轮次，属于事后筛选，不能替代独立空闲复测。','']
  lines+=table(['配置','节点 0 至 7 晚发轮数','参照轮数','参照 e0 单卡','参照全齐慢卡'],
   [[r['case'],', '.join(map(str,s['late_by_node'])),str(s['n']),fmt(s['e0']) if s['n'] else '—',fmt(s['all_ready']) if s['n'] else '—'] for r in rows for s in [r['sensitivity']]])
  for k,label in [('ready','单卡就绪时刻'),('ready_max64','慢卡就绪时刻'),('first','首行发起'),('expert_bw','单专家有效带宽，窗口会重叠'),('prefix_bw','从 e0 到当前专家的累计带宽')]:
   lines+=['','### '+label,'']+table(['配置']+['e'+str(i) for i in range(9)],[[r['case']]+list(map(fmt,r[k])) for r in rows])
  lines+=['']
 name=OUT/'P0-P4'
 name.with_suffix('.md').write_text('\n'.join(lines),encoding='utf8')
 name.with_suffix('.json').write_text(json.dumps(result,indent=2))
 with zipfile.ZipFile(name.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for p in evidence+[name.with_suffix('.md'),name.with_suffix('.json')]:
   z.write(p,p.name)
 with zipfile.ZipFile(name.with_suffix('.zip')) as z: assert z.testzip() is None
if __name__=='__main__':
 assert sys.argv[1:]
 emit(sys.argv[1:])
