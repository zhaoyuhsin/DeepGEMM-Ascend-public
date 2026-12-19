#pragma once
// Included inside comm_scenario_test::d96. Owners 9..24 on the metadata
// side send after scatter. Each owns four destinations and a distinct SQ.
// GM scratch is private to this rank. Never reuse a queue snapshot: prepare
// it on the same stream before each cache trial, after the last CQ drain.
constexpr uint32_t SNAP=131072, STAGE=10000000, SNAP_BYTES=4096;
static_assert(SNAP+16*SNAP_BYTES<SRC && BOX+128*PACKET<=STAGE &&
              STAGE+128*PACKET<16*1024*1024);
__aicore__ inline void send_e0(__gm__ uint8_t* b,__gm__ int64_t* offsets,
    __gm__ void* channels,__gm__ int64_t* r,uint32_t rank,uint32_t sender,
    uint32_t mode,uint32_t lane,uint32_t slots){
    constexpr uint32_t off=(sizeof(urma::State<64>)+31)/32*32;
    static_assert(off+384<=SNAP_BYTES && SNAP_BYTES<kPayloadOffset);
    constexpr ub_ptr<uint8_t> mem(1,SNAP_BYTES,0);
    constexpr ub_ptr<uint64_t> wqe(1,48,off);
    constexpr ub_ptr<bfloat16_t> snapshot(1,SNAP_BYTES/2,0);
    auto* st=reinterpret_cast<__ubuf__ urma::State<64>*>(mem.ptr());
    auto* gm=reinterpret_cast<__gm__ bfloat16_t*>(b+SNAP+sender*SNAP_BYTES);
    urma::Jetty<64,2,3,kWqeDone> jet(st,wqe.ptr(),rank);
    bool cross=mode==18 || mode==20 || mode==24;
    bool cached=mode==17 || mode==19 || mode==20;
    bool ur=mode!=14;
    int64_t init0=tick();
    if(cached){
        copy_gm_to_ub(snapshot,gm,1,SNAP_BYTES,SNAP_BYTES,SNAP_BYTES,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2,PIPE_S>(kReadDone);wait<PIPE_MTE2,PIPE_S>(kReadDone);
        asc_sync_data_barrier(DSB_UB);
        // The local queue is idle between preparation and this invocation.
        auto head=asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(st->sq_head));
        assert(st->head==uint32_t(head) && st->completions==uint32_t(head>>32));
        assert(st->completed==asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(st->cq_tail)));
    }else if(ur)jet.init(channels,sender,lane==0?UINT32_MAX:lane-1,32,mode>=22?sender:0,mode>=22?16:1);
    int64_t init1=tick();
    if(mode==21){
        asc_sync_data_barrier(DSB_UB);
        copy_ub_to_gm(gm,snapshot,1,SNAP_BYTES/2,SNAP_BYTES,asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        retire();
        wait<PIPE_MTE3,PIPE_S>(kWqeDone,0);wait<PIPE_MTE3,PIPE_S>(kWqeDone,1);
        return;
    }
    notify<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    uint32_t sent=0,posted=0;
    int64_t first=0, db=0;
    for(uint32_t dst=sender;dst<64;dst+=16){
        if(cross && dst/32==rank/32)continue;
        const uint64_t plan=until(tag(b,LOCAL,dst));
        const uint32_t c=(plan>>48)&32767, tok=((plan>>32)&65535)/8;
        for(uint32_t s=0;s<c;s++){
            if(!first)first=tick();
            uint32_t item=dst*2+s, target=BOX+(2*rank+s)*PACKET;
            bool use_urma=ur && dst/8!=rank/8;
            auto* out=use_urma?b+STAGE+item*PACKET:b+asc_load_dev(offsets+dst)+target;
            packed_write(b,out,tok+s*72,item,sent%slots);
            // One complete 7424 B staging area per WQE. Payload and descriptors
            // share the same ordered MTE3 stream; drain before ringing the SQ.
            if(use_urma){post<false,0>(jet,dst,target,out,PACKET,1,0);++posted;}
            ++sent;
        }
    }
    int64_t built=tick();
    if(posted){
        jet.begin_stage(st->head);
        jet.append_checkpoint(st->head);
        jet.advance_checkpoint();
        jet.flush_stage();
        retire();
        jet.commit();
        db=tick();
        while(jet.poll()!=st->completions)assert(tick()-db<10000000000LL);
        st->start_head=st->head;
    }
    wait<PIPE_MTE3,PIPE_MTE2,kMemSlots>(kMemSlotReady);
    wait<PIPE_MTE3,PIPE_S>(kWqeDone,0);wait<PIPE_MTE3,PIPE_S>(kWqeDone,1);
    retire();
    int64_t done=tick();
    asc_store_dev(r+2,init0);asc_store_dev(r+3,init1);
    asc_store_dev(r+4,first);asc_store_dev(r+5,built);asc_store_dev(r+6,db);
    asc_store_dev(r+7,done);asc_store_dev(r+8,int64_t(sent));asc_store_dev(r+9,int64_t(posted));
}
