#pragma once
#include <comm_scenario_test/kernel.hpp>

// BS96 only. 32 metadata blocks + 32 communication owners. All addresses
// are offsets into a per-rank 16 MiB SymmBuffer, never process pointers.
namespace comm_scenario_test::d96 {
constexpr uint32_t H=7168, SF=224, SRC=1000000, OUT=2000000, BOX=8000000;
constexpr uint32_t IDX=0, WEIGHT=4096, COUNT=8192, EXTRA=16384, PREFIX=24576;
constexpr uint32_t PUBLISHED=32768, DONE=36864, READY=49152, LOCAL=53248, SENT=65536;
constexpr uint32_t SRC_S=SRC+96*H, OUT_S=OUT+768*H, BOX_S=BOX+1152*H;
static_assert(BOX_S+1152*SF < 16*1024*1024 && OUT_S+768*SF<=BOX);
constexpr uint32_t PACKET=7424, FOOT=H+SF, HEADERS=65536, EARLY=kPayloadOffset+8*PACKET;
static_assert(BOX+1152*PACKET<16*1024*1024 && EARLY+PACKET<=kUBBytes);
constexpr PipeEvent<PIPE_MTE2,PIPE_S> kReadDone{4};
__aicore__ inline int64_t tick(){return asc_get_system_cycle();}
__aicore__ inline void vf_end(){
    notify<PIPE_V,PIPE_S>(kBuilt);wait<PIPE_V,PIPE_S>(kBuilt);
    asc_sync_data_barrier(DSB_DDR);
}
__aicore__ inline uint64_t until(__gm__ uint64_t* p){
    const auto t=tick();uint64_t v;
    while (!(v=asc_load_dev(p))) assert(tick()-t<2000000000LL);
    return v;
}
__aicore__ inline auto tag(__gm__ uint8_t* b,uint32_t off,uint32_t i){
    return reinterpret_cast<__gm__ uint64_t*>(b+off)+i;
}
// Each producer buckets its two destination ranks, using the actual TopK
// and weight buffers. Stabilize the order within the two-slot Balanced case.
__simt_vf__ __launch_bounds__(256) inline void scatter(__gm__ uint8_t* b,__gm__ int64_t* offsets,
                                                        uint32_t rank,uint32_t core,uint32_t mode) {
    __ubuf__ uint32_t n[32];
    __ubuf__ uint32_t indices[64];
    uint32_t tid=threadIdx.x;
    if(tid<18)n[tid]=0;
    asc_syncthreads();
    for(uint32_t i=tid;i<768;i+=256){
        uint32_t x=asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(b+IDX)+i);
        if(x/18==core){
            uint32_t slot=asc_atomic_add(n+x%18,1u);
            assert(slot<2);indices[(x%18)*2+slot]=i;
        }
    }
    asc_syncthreads();
    if(tid<18){
        uint32_t dst=core*2+tid/9,e=tid%9,c=n[tid];
        assert(c==1 || c==2);
        uint32_t a=indices[2*tid],z=c==2?indices[2*tid+1]:a;
        if(a>z){uint32_t tmp=a;a=z;z=tmp;}
        auto* peer=b+asc_ldcg(offsets+dst);
        auto* w=reinterpret_cast<__gm__ uint32_t*>(b+WEIGHT);
        uint64_t x=(1ULL<<63)|(uint64_t(c)<<48)|(uint64_t(a)<<32)|asc_ldcg(w+a);
        uint64_t extra=(1ULL<<63)|(uint64_t(z)<<32)|asc_ldcg(w+z);
        if(mode==8 || (mode>=13 && e==0 && ((mode!=18 && mode!=20 && mode!=24) || dst/32!=rank/32))){
            auto* hdr=reinterpret_cast<__gm__ uint64_t*>(b+HEADERS)+8*(e*64+dst);
            asc_stcg(hdr,x);
            if(c==2)asc_stcg(hdr+4,extra|(uint64_t(c)<<48));
        }else if(mode!=9 && !(mode==11 && e==0)){
            asc_stcg(reinterpret_cast<__gm__ uint64_t*>(peer+COUNT)+rank*16+e,x);
            if(c==2)asc_stcg(reinterpret_cast<__gm__ uint64_t*>(peer+EXTRA)+rank*16+e,extra);
        }
        asc_stcg(reinterpret_cast<__gm__ uint64_t*>(b+LOCAL)+e*64+dst,x);
    }
    asc_syncthreads();
}
__simt_vf__ __launch_bounds__(32) inline void scan(__gm__ uint8_t* b,uint32_t e,uint32_t mode,uint32_t rank){
    const uint32_t lane=threadIdx.x;
    uint32_t carry=0;
    for(uint32_t wave=0;wave<64;wave+=32){
        uint32_t src=wave+lane;
        auto* p=reinterpret_cast<__gm__ uint64_t*>(b+COUNT)+src*16+e;
        if(mode==8 || (mode>=13 && e==0 && ((mode!=18 && mode!=20 && mode!=24) || src/32!=rank/32)))p=reinterpret_cast<__gm__ uint64_t*>(b+BOX+(e*64+src)*2*PACKET+FOOT);
        uint64_t x;auto t=clock64();
        while(!((x=asc_ldcg(p))>>63))assert(uint64_t(clock64()-t)<3300000000ULL);
        uint32_t sum=(x>>48)&32767;
        for(uint32_t k=1;k<32;k*=2){
            uint32_t other=asc_shfl_up(sum,k);
            if(lane>=k)sum+=other;
        }
        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(b+PREFIX)+64*e+src,carry+sum);
        carry+=asc_shfl(sum,31);
    }
    assert(carry==85+(e<3));
    asc_syncthreads();
}
__simt_vf__ __launch_bounds__(32) inline void observe(__gm__ uint8_t* b,uint32_t e,uint32_t per_shard){
    auto* p=reinterpret_cast<__gm__ uint32_t*>(b+DONE+(4*e+threadIdx.x%4)*128);
    auto t=clock64();
    if(threadIdx.x<4)
        while(asc_ldcg(p)!=per_shard)assert(uint64_t(clock64()-t)<3300000000ULL);
    asc_syncthreads();
}
// Synthetic data excludes byte 0x7f. Never consume a row on a trailing flag.
__simt_vf__ __launch_bounds__(256) inline void capture96(__gm__ uint32_t* src,__ubuf__ uint32_t* data,uint32_t words){
    auto t=clock64();
    for(uint32_t i=threadIdx.x;i<words;i+=256){
        uint32_t x,y;
        do{
            x=asc_ldcg(src+i);y=x^0x7f7f7f7fu;
            assert(uint64_t(clock64()-t)<3300000000ULL);
        }while((y-0x01010101u)&~y&0x80808080u);
        data[i]=x;
    }
    asc_syncthreads();
}
__aicore__ inline void transfer(__gm__ uint8_t* a,__gm__ uint8_t* s,
    __gm__ uint8_t* d,__gm__ uint8_t* ds,uint32_t slot,bool capture){
    const uint32_t ub=kPayloadOffset+slot*7424;
    ub_ptr<bfloat16_t> v(1,H/2,ub), f(1,SF/2,ub+H);
    wait<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
    if(capture){
        // Previous slot owner must release UB to the vector pipe before overwriting.
        retire();
        asc_vf_call<capture96>(cce::dim3(256),reinterpret_cast<__gm__ uint32_t*>(a),reinterpret_cast<__ubuf__ uint32_t*>(v.ptr()),H/4);
        vf_end();
        asc_vf_call<capture96>(cce::dim3(256),reinterpret_cast<__gm__ uint32_t*>(s),reinterpret_cast<__ubuf__ uint32_t*>(f.ptr()),SF/4);
        vf_end();asc_sync_data_barrier(DSB_UB);
    }else{
        copy_gm_to_ub(v,reinterpret_cast<__gm__ bfloat16_t*>(a),1,H,H,H,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        copy_gm_to_ub(f,reinterpret_cast<__gm__ bfloat16_t*>(s),1,SF,SF,SF,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
        wait<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
    }
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(d),v,1,H/2,H,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(ds),f,1,SF/2,SF,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    notify<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
}
// P2. Build one contiguous Token + Scale + 32-byte padded metadata footer in UB.
__aicore__ inline void packed_write(__gm__ uint8_t* b,__gm__ uint8_t* dest,uint32_t t,
                                    uint32_t item,uint32_t slot){
    uint32_t ub=kPayloadOffset+slot*PACKET;
    ub_ptr<bfloat16_t> data(1,PACKET/2,ub),sf(1,SF/2,ub+H),footer(1,16,ub+FOOT);
    wait<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
    copy_gm_to_ub(data,reinterpret_cast<__gm__ bfloat16_t*>(b+SRC+t*H),1,H,H,H,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    copy_gm_to_ub(sf,reinterpret_cast<__gm__ bfloat16_t*>(b+SRC_S+t*SF),1,SF,SF,SF,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    copy_gm_to_ub(footer,reinterpret_cast<__gm__ bfloat16_t*>(b+HEADERS+32*item),1,32,32,32,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
    notify<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);wait<PIPE_MTE2,PIPE_MTE3>(kMemLoaded,slot);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(dest),data,1,PACKET/2,PACKET,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    notify<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,slot);
}
// A separate UB area lets one guaranteed first row be captured before the prefix.
// P3 verifies the same bytes at the final address, without copying back to GM.
__aicore__ inline void check_row(__gm__ uint8_t* a,__gm__ uint8_t* sf){
    ub_ptr<uint32_t> v(1,H/4,EARLY),s(1,SF/4,EARLY+H);
    asc_vf_call<capture96>(cce::dim3(256),reinterpret_cast<__gm__ uint32_t*>(a),v.ptr(),H/4);
    vf_end();
    asc_vf_call<capture96>(cce::dim3(256),reinterpret_cast<__gm__ uint32_t*>(sf),s.ptr(),SF/4);
    vf_end();asc_sync_data_barrier(DSB_UB);
}
__aicore__ inline void publish_early(__gm__ uint8_t* b,uint32_t row){
    ub_ptr<bfloat16_t> v(1,H/2,EARLY),s(1,SF/2,EARLY+H);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(b+OUT+row*H),v,1,H/2,H,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(b+OUT_S+row*SF),s,1,SF/2,SF,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
}
__aicore__ inline uint32_t physical(uint32_t t,uint32_t pack){
    if(pack==1)return t;
    return t<24?2*t:(t>=72?2*(t-72)+1:t+24);
}
#include <comm_scenario_test/split96.hpp>
template<uint32_t World>
__global__ __mix__(0,1) void run(__gm__ uint8_t* b,__gm__ int64_t* offsets,__gm__ void* channels,
 __gm__ int64_t* trace,uint32_t rank,uint32_t mode,uint32_t slots,uint32_t group,uint32_t pack,uint32_t lane,
 uint32_t window,uint32_t probe){
    asc_init();
    const uint32_t id=asc_get_block_idx(), core=id/2;
    auto* rec=trace+id*9*12;
    const bool split=mode>=14;
    const uint32_t receivers=split?group:0;
    if(mode==21){
        if((id&1)==0 && core>=9 && core<25)send_e0(b,offsets,channels,rec,rank,core-9,mode,lane,slots);
        return;
    }
    asc_store_dev(rec,tick());
    if((id&1)==0){
        asc_vf_call<scatter>(cce::dim3(256),b,offsets,rank,core,mode);vf_end();
        asc_store_dev(rec+1,tick());
        if(split && core>=9 && core<25)send_e0(b,offsets,channels,rec,rank,core-9,mode,lane,slots);
        if(core<9){
            if(mode!=9 && !(mode==11 && core==0)){
                asc_vf_call<scan>(cce::dim3(32),b,core,mode,rank);vf_end();
            }
            asc_store_dev(rec+2,tick());
            asc_store_dev(tag(b,PUBLISHED,core),uint64_t(1));
            const uint32_t owners=receivers && core<2?(core==0?receivers:32-receivers):32;
            asc_vf_call<observe>(cce::dim3(32),b,core,owners/4);vf_end();
            asc_store_dev(rec+3,tick());
            asc_store_dev(tag(b,READY,core),uint64_t(1));
        }
        return;
    }
    bool ur=mode==2 || mode==3 || (mode==4 && core%4==rank%4);
    // modes 6=P0, 7=P1, 8=P2, 9=P3, 10=P4, 11=P3+P4, 12=P1 control, 13=P2 on e0 only.
    constexpr ub_ptr<uint8_t> mem(1,sizeof(urma::State<64>),0);
    constexpr uint32_t off=(sizeof(urma::State<64>)+31)/32*32;
    constexpr ub_ptr<uint64_t> wqe(1,48,off);
    static_assert(off+384<kPayloadOffset);
    auto* st=reinterpret_cast<__ubuf__ urma::State<64>*>(mem.ptr());
    urma::Jetty<64,2,3,kWqeDone> jet(st,wqe.ptr(),rank);
    if(ur)jet.init(channels,core,lane==0?UINT32_MAX:lane-1,32);
    notify<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    constexpr ub_ptr<uint32_t> mark(1,8,24576);
    for(uint32_t i=0;i<8;i++)mark.ptr()[i]=(i==0);
    asc_sync_data_barrier(DSB_UB);
    uint32_t slot=0;
    for(uint32_t e=0;e<9;e++,rec+=12){
        if(receivers && e<2 && (core<receivers)!=(e==0))continue;
        uint32_t owner=receivers && e==1?core-receivers:core;
        uint32_t stride=receivers && e<2?(e==0?receivers:32-receivers):32;
        bool packed_rx=split && e==0;
        if(e>=window)until(tag(b,READY,e-window));
        uint32_t n=85+(e<3),start=e*85+(e<3?e:3);
        bool direct=mode==9 || (mode==11 && e==0);
        bool push=mode==1 || mode==3 || mode==5 || (mode>=6 && mode<=9) || mode==12 || ((mode==10 || mode==11 || mode==13) && e==0);
        bool paired=mode==7 || mode==12;
        uint32_t posted=0, sent=0, received=0;
        int64_t route_cycles=0,check_cycles=0;
        int64_t first=0,last=0;
        if(push){
            for(uint32_t j=0;j<2;j++){
                uint32_t dst=group==0?(core*2+j):core+32*((rank/32)^j^(group==2));
                if(mode==5 && rank/32==dst/32)continue;
                const uint64_t plan=until(tag(b,LOCAL,e*64+dst));
                uint32_t count=(plan>>48)&32767;
                uint32_t tok=((plan>>32)&65535)/8;
                for(uint32_t s=0;s<count;){
                    uint32_t row=(e*64+rank)*2+s;
                    uint32_t t=physical(tok+s*72,pack);
                    uint32_t k=(ur && dst/8!=rank/8 && pack==2)?count:1;
                    if(!first)first=tick();
                    if(ur && dst/8!=rank/8){
                        post<false,0>(jet,dst,BOX+row*H,b+SRC+t*H,k*H,1,0);
                        post<false,0>(jet,dst,BOX_S+row*SF,b+SRC_S+t*SF,k*SF,1,0);
                        posted+=2;
                    }else{
                        auto* remote=b+asc_load_dev(offsets+dst);
                        if(mode==8 || (mode==13 && e==0))packed_write(b,remote+BOX+row*PACKET,t,2*(e*64+dst)+s,slot);
                        else if(direct){
                            uint32_t target=start+(12*rank+8-e)/9+s;
                            transfer(b+SRC+t*H,b+SRC_S+t*SF,remote+OUT+target*H,remote+OUT_S+target*SF,slot,false);
                        }else transfer(b+SRC+t*H,b+SRC_S+t*SF,remote+BOX+row*H,remote+BOX_S+row*SF,slot,false);
                        slot=(slot+1)%slots;
                    }
                    s+=k;sent+=k;last=tick();
                }
            }
            if(posted)drain(jet);
        }
        int64_t tx_done=tick();
        uint32_t early_id=2*(e*64+core);
        if(mode==7){
            // At least one hit from each source for this Balanced shape.
            check_row(b+BOX+early_id*H,b+BOX_S+early_id*SF);
        }
        int64_t wait_begin=tick();
        if(!direct)until(tag(b,PUBLISHED,e));
        int64_t rx=tick();
        asc_store_dev(rec+1,rx);
        if(mode==12){check_row(b+BOX+early_id*H,b+BOX_S+early_id*SF);check_cycles=tick()-rx;}
        if(direct){
            for(uint32_t i=core;i<n;i+=32){
                uint32_t row=start+(i*(n==86?3u:2u))%n;
                check_row(b+OUT+row*H,b+OUT_S+row*SF);
                received++;last=tick();
            }
            check_cycles=last-rx;
        }else{
        // Pack2 changes ownership to keep each source's two slots on one owner.
        for(uint32_t phase=0;phase<(!split && group?2u:1u);phase++){
            for(uint32_t j=owner;j<((paired || pack==2)?64u:n);j+=stride){
                auto* pref=reinterpret_cast<__gm__ uint32_t*>(b+PREFIX)+e*64;
                uint32_t src=j,idx=0;
                if(pack==1 && !paired){
                    idx=(j*(n==86?3u:2u))%n;
                    uint32_t lo=0,hi=63;
                    while(lo<hi){
                        uint32_t mid=(lo+hi)/2;
                        if(asc_load_dev(pref+mid)<=idx)lo=mid+1;else hi=mid;
                    }
                    src=lo;
                }
                if(!split && group && (((rank/32)^(src/32)^(group==2))!=phase))continue;
                uint32_t begin=src?asc_load_dev(pref+src-1):0;
                uint32_t total=asc_load_dev(pref+src)-begin;
                uint32_t s=(paired || pack==2)?0:idx-begin;
                const uint32_t end=(paired || pack==2)?total:s+1;
                assert(s<total && total<=2);
                for(;s<end;){
                    uint64_t route=0;
                    const bool inbox_rx=packed_rx && ((mode!=18 && mode!=20 && mode!=24) || src/32!=rank/32);
                    if(!inbox_rx && (!push || mode<6 || mode==10)){
                        const auto rt=tick();
                        route=until(tag(b,s?EXTRA:COUNT,src*16+e));
                        route_cycles+=tick()-rt;
                    }
                    uint32_t t=physical(((route>>32)&65535)/8,pack);
                    uint32_t row=start+begin+s, k=1;
                    bool from_push=inbox_rx || (push && (mode!=5 || src/32!=rank/32));
                    if(!first)first=tick();
                    if(from_push){
                        uint32_t inbox=2*(e*64+src)+s;
                        const auto ct=tick();
                        if(paired && j==core && s==0){
                            publish_early(b,row);
                        }else{
                            auto* a=(inbox_rx || mode==8 || (mode==13 && e==0))?b+BOX+inbox*PACKET:b+BOX+inbox*H;
                            auto* sf=(inbox_rx || mode==8 || (mode==13 && e==0))?a+H:b+BOX_S+inbox*SF;
                            transfer(a,sf,b+OUT+row*H,b+OUT_S+row*SF,slot,true);
                            slot=(slot+1)%slots;
                        }
                        check_cycles+=tick()-ct;
                    }else if(ur && src/8!=rank/8){
                        k=end-s;
                        if(k==2){
                            uint64_t extra=until(tag(b,EXTRA,src*16+e));
                            assert(physical(((extra>>32)&65535)/8,pack)==t+1);
                        }
                        post<true,0>(jet,src,SRC+t*H,b+OUT+row*H,k*H,1,0);
                        post<true,0>(jet,src,SRC_S+t*SF,b+OUT_S+row*SF,k*SF,1,0);
                        posted+=2;
                    }else{
                        auto* remote=b+asc_load_dev(offsets+src);
                        transfer(remote+SRC+t*H,remote+SRC_S+t*SF,b+OUT+row*H,b+OUT_S+row*SF,slot,false);
                        slot=(slot+1)%slots;
                    }
                    received+=k;s+=k;last=tick();
                }
            }
        }
        }
        if(paired)check_cycles+=mode==7?wait_begin-tx_done:0;
        if(!push && posted)drain(jet);
        if(probe){
            notify<PIPE_MTE2,PIPE_S>(kReadDone);wait<PIPE_MTE2,PIPE_S>(kReadDone);
            asc_store_dev(rec+4,tick());
            retire();asc_store_dev(rec+5,tick());
        }
        // Match production: same-stream MTE3 atomic, four progress shards.
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(reinterpret_cast<__gm__ uint32_t*>(b+DONE+(4*e+core%4)*128),mark.ptr(),1,8,32,asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
        asc_store_dev(rec+6,tick());
        if(probe){retire();asc_store_dev(rec+10,tick());}
        else if(e==0){
            asc_store_dev(rec+4,tx_done);asc_store_dev(rec+5,wait_begin);
            asc_store_dev(rec+10,route_cycles);asc_store_dev(rec+11,check_cycles);
        }
        asc_store_dev(rec+2,first);asc_store_dev(rec+3,last);
        asc_store_dev(rec+7,int64_t(received));asc_store_dev(rec+8,int64_t(sent));asc_store_dev(rec+9,int64_t(posted));
    }
    wait<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    wait<PIPE_MTE3,PIPE_S>(kWqeDone,0);wait<PIPE_MTE3,PIPE_S>(kWqeDone,1);
    retire();
}
} // namespace
