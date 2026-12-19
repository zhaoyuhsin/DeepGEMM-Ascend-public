#pragma once
#include <comm_scenario_test/dispatch96.hpp>
namespace comm_scenario_test::dyn96 {
using namespace deep_gemm;
using namespace d96;
// Timed observer of a disjoint, poisoned destination. Host checks all bytes after the batch.
__simt_vf__ __launch_bounds__(256) inline void visible(__gm__ uint32_t* a,uint32_t n) {
    auto t=clock64();
    for(uint32_t k=threadIdx.x;k<(n+127)/128;k+=256){
        uint32_t i=(k+1)*128>n?n-1:(k+1)*128-1;
        while(asc_ldcg(a+i)==0x7f7f7f7fu)assert(uint64_t(clock64()-t)<500000000ULL);
    }
    asc_syncthreads();
}
template<uint32_t World>
__global__ __mix__(0,1) void run(__gm__ uint8_t* b,__gm__ int64_t* offsets,__gm__ void* channels,
 __gm__ int64_t* trace,uint32_t rank,uint32_t mode,uint32_t slots,uint32_t group,uint32_t pack,uint32_t lane,
 uint32_t window,uint32_t probe){
    asc_init();
    const uint32_t id=asc_get_block_idx(), c=id/2;
    const int64_t zero=asc_load_dev(trace);
    const uint32_t n=asc_load_dev(trace+1),bytes=asc_load_dev(trace+2),num=asc_load_dev(trace+3);
    const uint32_t period=asc_load_dev(trace+4),reps=asc_load_dev(trace+5),split=asc_load_dev(trace+6);
    if(c>=n)return;
    const uint32_t strat=asc_load_dev(trace+80);
    const uint32_t peer=asc_load_dev(trace+16+c);
    const bool observer=(id%2==0);
    const bool wr=mode&1;
    if(observer && (!wr || !asc_load_dev(trace+48+c)))return;
    if(!observer && peer>=64)return;
    constexpr uint32_t off=(sizeof(urma::State<64>)+31)/32*32;
    constexpr ub_ptr<uint8_t> mem(1,sizeof(urma::State<64>),0);
    constexpr ub_ptr<uint64_t> wqe(1,48,off);
    auto st=reinterpret_cast<__ubuf__ urma::State<64>*>(mem.ptr());
    urma::Jetty<64,2,3,kWqeDone> jet(st,wqe.ptr(),rank);
    auto t0=tick();
    if(!observer && mode>=2)jet.init(channels,c,lane?lane-1:UINT32_MAX,32,peer,64);
    auto t1=tick();
    auto* r=reinterpret_cast<__gm__ int64_t*>(b)+id*64*8;
    const uint32_t step=bytes*reps;
    auto* other=(!observer && mode<2)?b+asc_load_dev(offsets+peer):b;
    if(!observer && mode<2)notify<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    for(uint32_t i=0;i<num;i++,r+=8){
        const int64_t target=zero+int64_t(i)*period;
        const uint32_t src=1048576+(i*n+c)*step,dst=201326592+(i*n+c)*step;
        auto* a=wr?b+src:other+src;
        auto* d=wr?other+dst:b+dst;
        constexpr ub_ptr<bfloat16_t> staged(1,32768,kPayloadOffset);
        if(!observer && mode==1 && strat==1){
            copy_gm_to_ub(staged,reinterpret_cast<__gm__ bfloat16_t*>(a),1,bytes,bytes,bytes,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2,PIPE_S>(kReadDone);wait<PIPE_MTE2,PIPE_S>(kReadDone);
        }
        while(tick()<target){}
        int64_t begin=tick(),mid=0,done=0,db=0;
        if(observer){
            asc_vf_call<visible>(cce::dim3(256),reinterpret_cast<__gm__ uint32_t*>(b+dst),step/4);
            vf_end();done=tick();
            if(strat==1 || strat==2){
               uint32_t sender=asc_load_dev(trace+96+c);
               asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(b+asc_load_dev(offsets+sender)+524288+c*8192+i*128),uint64_t(1));
            }
        }else if(mode<2){
            if(strat==1 && wr){
                copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(d),staged,1,bytes/2,bytes,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                retire();done=tick();
            }else if(strat>=3 && !wr){
                uint32_t ns=strat==3?1:strat==4?2:8;
                for(uint32_t j=0;j<reps;j++){
                    uint32_t ix=j%ns;
                    ub_ptr<bfloat16_t> ub(1,bytes/2,kPayloadOffset+ix*bytes);
                    wait<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,ix);
                    copy_mem_chunk(a+j*bytes,d+j*bytes,bytes,ub,ix);
                    notify<PIPE_MTE3,PIPE_MTE2>(kMemSlotReady,ix);
                }
                retire();done=tick();
            }else if(reps>1){
                uint32_t slot=0;
                for(uint32_t j=0;j<reps;j++)copy_mem_pipelined(a+j*bytes,d+j*bytes,bytes,slot);
                mid=tick();retire();done=tick();
            }else{
                constexpr uint32_t chunk=65536;
                constexpr ub_ptr<bfloat16_t> buf(1,chunk/2,kPayloadOffset);
                for(uint32_t j=0;j<bytes;j+=chunk){
                    uint32_t len=bytes-j>chunk?chunk:bytes-j;
                    uint32_t f=split?7168:len;
                    copy_gm_to_ub(buf,reinterpret_cast<__gm__ bfloat16_t*>(a+j),1,f,f,f,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    if(split){
                        constexpr ub_ptr<bfloat16_t> scale(1,112,kPayloadOffset+7168);
                        copy_gm_to_ub(scale,reinterpret_cast<__gm__ bfloat16_t*>(a+j+7168),1,224,224,224,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    }
                    notify<PIPE_MTE2,PIPE_S>(kReadDone);wait<PIPE_MTE2,PIPE_S>(kReadDone);
                    mid=tick();
                    copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(d+j),buf,1,f/2,f,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                    if(split){
                        constexpr ub_ptr<bfloat16_t> scale(1,112,kPayloadOffset+7168);
                        copy_ub_to_gm(reinterpret_cast<__gm__ bfloat16_t*>(d+j+7168),scale,1,112,224,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                    }
                    retire();
                }
                done=tick();
            }
        }else{
            for(uint32_t j=0;j<reps;j++){
                uint32_t pos=j*bytes;
                if(wr)post<false,0>(jet,peer,dst+pos,b+src+pos,split?7168:bytes,1,0);
                else post<true,0>(jet,peer,src+pos,b+dst+pos,split?7168:bytes,1,0);
                if(split){
                    if(wr)post<false,0>(jet,peer,dst+7168,b+src+7168,224,1,0);
                    else post<true,0>(jet,peer,src+7168,b+dst+7168,224,1,0);
                }
            }
            jet.begin_stage(st->head);jet.append_checkpoint(st->head);jet.advance_checkpoint();
            jet.flush_stage();retire();mid=tick();jet.commit();db=tick();
            while(jet.poll()!=st->completions)assert(tick()-db<500000000LL);
            st->start_head=st->head;done=tick();
        }
        if(!observer && wr && (strat==1 || strat==2)){
           until(reinterpret_cast<__gm__ uint64_t*>(b+524288+c*8192+i*128));
           mid=tick();
        }
        asc_store_dev(r,begin);asc_store_dev(r+1,mid);asc_store_dev(r+2,done);asc_store_dev(r+3,db);
        asc_store_dev(r+4,t0);asc_store_dev(r+5,t1);
    }
    if(!observer && mode<2)wait<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    if(!observer && mode>=2){wait<PIPE_MTE3,PIPE_S>(kWqeDone,0);wait<PIPE_MTE3,PIPE_S>(kWqeDone,1);}
    retire();
}
}
