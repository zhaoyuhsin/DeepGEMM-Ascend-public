#pragma once
#include <comm_scenario_test/dispatch96.hpp>

// Dynamic BS96 benchmark: no device path sees the route generator, its seed,
// expert lengths, offsets or token order before the kernel is launched.
namespace comm_scenario_test::dyn96 {
using namespace deep_gemm;
using namespace d96;
constexpr uint32_t OVER=131072, PLAN=65536, IN=2*1024*1024, TX=3*1024*1024;
constexpr uint32_t FINAL=4*1024*1024, CAP=64*96, FS=FINAL+9*CAP*H, BYTES=H+SF;
static_assert(OVER+9*64*96*8<SRC && SRC_S+96*SF<IN && IN+128*BYTES<=TX && TX+128*BYTES<=FINAL && FS+9*CAP*SF<400*1024*1024);
constexpr uint64_t VALID=1ULL<<63;
__simt_vf__ __launch_bounds__(256) inline void bucket(__gm__ uint8_t* b,__gm__ int64_t* offsets,
                                                      uint32_t core,uint32_t rank){
    __ubuf__ uint32_t n[32], ids[18*96];
    uint32_t th=threadIdx.x;
    if(th<18)n[th]=0;
    asc_syncthreads();
    for(uint32_t i=th;i<768;i+=256){
        auto x=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(b)+i);
        if(x/18==core){
            uint32_t u=x%18,k=asc_atomic_add(n+u,1u);
            assert(k<96);
            ids[u*96+k]=i;
        }
    }
    asc_syncthreads();
    // One lane per destination expert. Coalesce the first two records.
    // Rare extra slots are ranked by TopK position without a fixed count cap.
    if(th<18){
        uint32_t dst=core*2+th/9,e=th%9,c=n[th];
        auto* peer=b+asc_ldcg(offsets+dst);
        auto* weight=reinterpret_cast<__gm__ uint32_t*>(b+WEIGHT);
        uint32_t a=768,z=768;
        for(uint32_t k=0;k<c;k++){
            uint32_t i=ids[96*th+k];
            if(i<a){z=a;a=i;}else if(i<z)z=i;
        }
        uint64_t word=VALID|(uint64_t(c)<<48);
        if(c)word|=(uint64_t(a)<<32)|asc_ldcg(weight+a);
        if(!e)asc_stcg(reinterpret_cast<__gm__ uint64_t*>(b+PLAN)+dst*2,word);
        asc_stcg(reinterpret_cast<__gm__ uint64_t*>(peer+COUNT)+rank*16+e,word);
        if(c>=2){
            uint64_t extra=VALID|(uint64_t(c)<<48)|(uint64_t(z)<<32)|asc_ldcg(weight+z);
            if(!e)asc_stcg(reinterpret_cast<__gm__ uint64_t*>(b+PLAN)+dst*2+1,extra);
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(peer+EXTRA)+rank*16+e,extra);
        }
        for(uint32_t k=2;k<c;k++){
            uint32_t next=768;
            for(uint32_t l=0;l<c;l++){
                uint32_t i=ids[96*th+l];
                if(i>z && i<next)next=i;
            }
            z=next;
            uint64_t x=VALID|(uint64_t(c)<<48)|(uint64_t(z)<<32)|asc_ldcg(weight+z);
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(peer+OVER)+(e*64+rank)*96+k,x);
        }
    }
    asc_syncthreads();
}
__simt_vf__ __launch_bounds__(32) inline void prefix(__gm__ uint8_t* b,uint32_t e){
    uint32_t lane=threadIdx.x,carry=0;
    for(uint32_t src=lane;src<64;src+=32){
        auto p=reinterpret_cast<__gm__ uint64_t*>(b+COUNT)+src*16+e;
        uint64_t x;auto t=clock64();
        while(!((x=asc_ldcg(p))>>63))assert(uint64_t(clock64()-t)<3000000000ULL);
        uint32_t sum=(x>>48)&32767;
        for(uint32_t s=1;s<32;s*=2){
            auto other=asc_shfl_up(sum,s);
            if(lane>=s)sum+=other;
        }
        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(b+PREFIX)+64*e+src,carry+sum);
        carry+=asc_shfl(sum,31);
    }
    assert(carry<=CAP);
    asc_syncthreads();
}
__aicore__ inline void packrow(__gm__ uint8_t* b,__gm__ uint8_t* out,uint32_t t,uint32_t slot){
    uint32_t ub=kPayloadOffset+slot*7424;
    ub_ptr<bfloat16_t> data(1,BYTES/2,ub),sf(1,SF/2,ub+H);
    wait<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
    copy_gm_to_ub(data,reinterpret_cast<__gm__ bfloat16_t*>(b+SRC+t*H),1,H,H,H,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    copy_gm_to_ub(sf,reinterpret_cast<__gm__ bfloat16_t*>(b+SRC_S+t*SF),1,SF,SF,SF,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    notify<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
    wait<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(out),data,1,BYTES/2,BYTES,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    notify<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
}
__aicore__ inline void send(__gm__ uint8_t* b,__gm__ int64_t* offsets,__gm__ void* channels,
    __gm__ int64_t* r,uint32_t rank,uint32_t sender,uint32_t mode,uint32_t group,uint32_t limit,uint32_t lane){
    constexpr uint32_t off=(sizeof(urma::State<64>)+31)/32*32;
    constexpr ub_ptr<uint8_t> mem(1,sizeof(urma::State<64>),0);
    constexpr ub_ptr<uint64_t> wqe(1,48,off);
    auto st=reinterpret_cast<__ubuf__ urma::State<64>*>(mem.ptr());
    urma::Jetty<64,2,3,kWqeDone> jet(st,wqe.ptr(),rank);
    int64_t init0=tick();
    if(mode>=2)jet.init(channels,sender,lane?lane-1:UINT32_MAX,32,sender,16);
    int64_t init1=tick();
    notify<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    uint32_t sent=0,posted=0,commits=0;
    int64_t first=0,db0=0,db1=0;
    for(uint32_t phase=0;phase<(group?2u:1u);phase++){
        uint32_t pending=0;
        for(uint32_t j=0;j<(group?2u:4u);j++){
            uint32_t dst=sender+16*(group?(2*((rank/32)^phase^(group==2))+(j^(rank&1))):j);
            if((mode==3 || (mode==1 && lane==1)) && rank/32==dst/32)continue;
            auto plan=until(tag(b,PLAN,dst*2));
            uint32_t n=(plan>>48)&32767;
            for(uint32_t s=0;s<n && s<limit;s++){
                uint32_t item=2*dst+s,remote=IN+(2*rank+s)*BYTES;
                auto x=s?until(tag(b,PLAN,item)):plan;
                uint32_t tok=((x>>32)&65535)/8;
                bool ur=mode>=2 && rank/8!=dst/8;
                if(!first)first=tick();
                auto* out=ur?b+TX+item*BYTES:b+asc_load_dev(offsets+dst)+remote;
                packrow(b,out,tok,sent);
                if(ur){post<false,0>(jet,dst,remote,out,BYTES,1,0);pending++;posted++;}
                sent++;
            }
        }
        if(pending){
            jet.begin_stage(st->head);jet.append_checkpoint(st->head);jet.advance_checkpoint();
            jet.flush_stage();retire();jet.commit();
            db1=tick();if(!db0)db0=db1;commits++;
        }
    }
    // No inter-group wait for the first CQ. Retire all submitted checkpoints.
    if(posted)while(jet.poll()!=st->completions)assert(tick()-db1<3000000000LL);
    wait<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    wait<PIPE_MTE3,PIPE_S>(kWqeDone,0);wait<PIPE_MTE3,PIPE_S>(kWqeDone,1);
    retire();
    asc_store_dev(r+2,init0);asc_store_dev(r+3,init1);asc_store_dev(r+4,first);
    asc_store_dev(r+5,db0);asc_store_dev(r+6,db1);asc_store_dev(r+7,tick());
    asc_store_dev(r+8,int64_t(sent));asc_store_dev(r+9,int64_t(posted));asc_store_dev(r+10,int64_t(commits));
}

// Validate all bytes in the same load that writes the two final planes.
// Up to four source slots per owner. Nothing relies on an always-present row.
template<uint32_t Threads>
__simt_vf__ __launch_bounds__(Threads) inline void consume(__gm__ uint8_t* b,uint32_t core,uint32_t rank,uint32_t mode,uint32_t limit){
    auto* pref=reinterpret_cast<__gm__ uint32_t*>(b+PREFIX);
    auto t=clock64();
    for(uint32_t part=0;part<2;part++){
        uint32_t src=core+32*((rank/32)^part);
        if(mode==3 && !part)continue;
        uint32_t start=src?asc_ldcg(pref+src-1):0;
        uint32_t count=asc_ldcg(pref+src)-start;
        for(uint32_t s=0;s<limit && s<count;s++){
            auto* a=reinterpret_cast<__gm__ uint32_t*>(b+IN+(2*src+s)*BYTES);
            for(uint32_t k=threadIdx.x;k<BYTES/4;k+=Threads){
                uint32_t v,y;
                do{
                    v=asc_ldcg(a+k);y=v^0x7f7f7f7fu;
                    assert(uint64_t(clock64()-t)<3300000000ULL);
                }while((y-0x01010101u)&~y&0x80808080u);
                uint32_t p=k<H/4?FINAL+(start+s)*H+4*k:FS+(start+s)*SF+4*k-H;
                asc_stcg(reinterpret_cast<__gm__ uint32_t*>(b+p),v);
            }
        }
    }
    asc_syncthreads();
}
template<uint32_t World>
__global__ __mix__(0,1) void run(__gm__ uint8_t* b,__gm__ int64_t* offsets,__gm__ void* channels,
 __gm__ int64_t* trace,uint32_t rank,uint32_t mode,uint32_t slots,uint32_t group,uint32_t pack,uint32_t lane,
 uint32_t window,uint32_t probe){
    asc_init();
    const uint32_t id=asc_get_block_idx(),core=id/2;
    auto* r=trace+id*9*12;
    asc_store_dev(r,tick());
    if((id&1)==0){
        asc_vf_call<bucket>(cce::dim3(256),b,offsets,core,rank);vf_end();
        asc_store_dev(r+1,tick());
        if(mode && core>=9 && core<25)send(b,offsets,channels,r,rank,core-9,mode,(mode==3 || (mode==1 && lane==1))?0u:group,pack,lane);
        if(core<9){
            asc_vf_call<prefix>(cce::dim3(32),b,core);vf_end();
            asc_store_dev(r+2,tick());
            asc_store_dev(tag(b,PUBLISHED,core),uint64_t(1));
            asc_vf_call<observe>(cce::dim3(32),b,core,8u);vf_end();
            asc_store_dev(r+3,tick());
            asc_store_dev(tag(b,READY,core),uint64_t(1));
        }
        return;
    }
    notify<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    constexpr ub_ptr<uint32_t> mark(1,8,24576);
    for(uint32_t i=0;i<8;i++)mark.ptr()[i]=(i==0);
    asc_sync_data_barrier(DSB_UB);
    uint32_t slot=0,pf=0,pfrow[4];int64_t pretime=0;
    const bool cross=mode==3 || (mode==1 && lane==1);
    // Lookahead controls depth only. For cross-only Push the two halves
    // are disjoint, so group selects the order of the following Pull reads.
    // The host uses the window field as a schedule selector only in the
    // cross+prefetch family. 1..4 grow slots at e2..e5, 5..8 cap lookahead
    // at 1..4 real rows. Always keep the expert window open in this family.
    uint32_t pfmax=4,expand=9,watermark=9;
    if(cross && probe==3){
        if(window<=4){
            if(group==1)watermark=window+1;
            else expand=group==2?window+5:window+1;
            group=0;
        }
        else if(window<=8)pfmax=window-4;
        window=9;
    }
    for(uint32_t e=0;e<9;e++,r+=12){
        // No spins or barrier. A fast owner can keep moving at its current
        // depth, then expand only when all shards of the named expert arrived.
        if(e==expand || (e>watermark && slots<8 && asc_load_dev(tag(b,READY,watermark))))slots=8;
        if(mode==0 && group==1 && e==1)slots=8;
        if(mode==0 && group==2 && e==2)slots=8;
        if(!mode && pack==2 && e==1 && lane==1)until(tag(b,READY,0));
        if(!mode && pack==2 && e==(lane?2:1) && lane!=1){
            auto delay_start=tick();
            while(tick()-delay_start<200000LL){}
        }
        if(e>=window)until(tag(b,READY,e-window));
        until(tag(b,PUBLISHED,e));asc_store_dev(r+1,tick());
        auto* pref=reinterpret_cast<__gm__ uint32_t*>(b+PREFIX)+e*64;
        uint32_t rx=0,np=0;
        int64_t first=0,last=0;
        const bool fused=mode && !e && probe!=0;
        const bool rows=probe==2 && !fused;
        uint32_t n=rows?asc_load_dev(pref+63):64;
        for(uint32_t j=core;j<n;j+=32){
            uint32_t src=j,idx=0;
            if(cross && probe==3 && e && group)
                src=j^(32u*((rank/32)^(group==2?1u:0u)));
            if(rows){
                idx=(j*(n%3?3u:(n%2?2u:1u)))%n;
                uint32_t lo=0,hi=63;
                while(lo<hi){
                    uint32_t mid=(lo+hi)/2;
                    if(asc_load_dev(pref+mid)<=idx)lo=mid+1;else hi=mid;
                }
                src=lo;
            }
            uint32_t begin=src?asc_load_dev(pref+src-1):0;
            uint32_t count=asc_load_dev(pref+src)-begin;
            uint32_t s=rows?idx-begin:0,end=rows?s+1:count;
            assert(count<=96 && end<=count);
            for(;s<end;s++){
                uint32_t row=e*CAP+begin+s;
                bool push=mode && !e && s<pack && (!cross || rank/32!=src/32);
                rx++;np+=push;
                if(e==1 && rx<=pf){
                    assert(pfrow[rx-1]==row);
                    if(!first)first=pretime;
                    uint32_t ub=kPayloadOffset+slot*7424;
                    ub_ptr<bfloat16_t> v(1,H/2,ub),f(1,SF/2,ub+H);
                    wait<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
                    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(b+FINAL+row*H),v,1,H/2,H,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(b+FS+row*SF),f,1,SF/2,SF,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                    notify<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
                    slot=(slot+1)%slots;last=tick();continue;
                }
                if(push && fused)continue;
                if(push){
                    auto* a=b+IN+(src*2+s)*BYTES;
                    if(!first)first=tick();
                    transfer(a,a+H,b+FINAL+row*H,b+FS+row*SF,slot,true);
                }else{
                    auto route=s==1?until(tag(b,EXTRA,src*16+e)):s?until(tag(b,OVER,(e*64+src)*96+s)):until(tag(b,COUNT,src*16+e));
                    auto* remote=b+asc_load_dev(offsets+src);
                    uint32_t t=((route>>32)&65535)/8;
                    if(!first)first=tick();
                    transfer(remote+SRC+t*H,remote+SRC_S+t*SF,b+FINAL+row*H,b+FS+row*SF,slot,false);
                }
                slot=(slot+1)%slots;last=tick();
            }
        }
        if(fused && np){
            if(!first)first=tick();
            if(cross && probe!=3 && group==1)asc_vf_call<consume<64>>(cce::dim3(64),b,core,rank,3u,pack);
            else if(cross && probe!=3 && group==2)asc_vf_call<consume<128>>(cce::dim3(128),b,core,rank,3u,pack);
            else asc_vf_call<consume<256>>(cce::dim3(256),b,core,rank,cross?3u:mode,pack);
        }
        // Only MTE2 may run ahead. No e1 write may stand before the e0 atomic.
        // If any metadata is missing, leave the row to the normal path.
        if(!e && probe==3 && window>1 && asc_load_dev(tag(b,PUBLISHED,1))){
            auto* pre=pref+64;
            bool more=true;
            for(uint32_t j=core;j<64 && more;j+=32){
                uint32_t src=j;
                if(cross && group)src=j^(32u*((rank/32)^(group==2?1u:0u)));
                uint32_t begin=src?asc_load_dev(pre+src-1):0;
                uint32_t cnt=asc_load_dev(pre+src)-begin;
                for(uint32_t s=0;s<cnt && pf<pfmax && pf<slots;s++){
                    auto route=asc_load_dev(s==0?tag(b,COUNT,src*16+1):s==1?tag(b,EXTRA,src*16+1):tag(b,OVER,(64+src)*96+s));
                    if(!route){more=false;break;}
                    auto* remote=b+asc_load_dev(offsets+src);
                    uint32_t t=((route>>32)&65535)/8;
                    uint32_t a=(slot+pf)%slots,ub=kPayloadOffset+a*7424;
                    ub_ptr<bfloat16_t> v(1,H/2,ub),sf(1,SF/2,ub+H);
                    if(!pf)pretime=tick();
                    wait<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,a);
                    copy_gm_to_ub(v,reinterpret_cast<__gm__ bfloat16_t*>(remote+SRC+t*H),1,H,H,H,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    copy_gm_to_ub(sf,reinterpret_cast<__gm__ bfloat16_t*>(remote+SRC_S+t*SF),1,SF,SF,SF,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    notify<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,a);
                    pfrow[pf++]=CAP+begin+s;
                }
            }
        }
        if(fused && np){vf_end();last=tick();}
        if(!e)asc_store_dev(r+10,int64_t(pf));
        asc_sync_data_barrier(DSB_DDR);asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(reinterpret_cast<__gm__ uint32_t*>(b+DONE+(4*e+core%4)*128),mark.ptr(),1,8,32,asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
        asc_store_dev(r+6,tick());asc_store_dev(r+2,first);asc_store_dev(r+3,last);
        asc_store_dev(r+7,int64_t(rx));asc_store_dev(r+8,int64_t(np));asc_store_dev(r+9,int64_t(rx-np));
    }
    wait<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);retire();
}
} // namespace
