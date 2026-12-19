"""Offline tests for the EP64 layout and the reporting contract."""
import unittest
import dispatch96 as d

class TestDispatch96(unittest.TestCase):
    def test_layout(self):
        d.check()
        self.assertEqual(d.CROSS, 4967424)
        for r in range(64):
            inc=d.incoming(r)
            self.assertEqual(len(set(inc)),768)
            self.assertEqual(sum(s//32!=r//32 for _,s,t in inc),384)
            self.assertEqual(sum(s==r for _,s,t in inc),12)

    def test_balanced_direct_and_footer(self):
        self.assertLess(d.BOX+1152*7424,16*1024*1024)
        for dst in range(64):
            for row,(e,src,t) in enumerate(d.incoming(dst)):
                start=85*e+min(e,3)
                slot=int(t>=72)
                self.assertEqual(start+(12*src+8-e)//9+slot,row)
                self.assertEqual(d.routes_cache[src][8*t+dst%8],9*dst+e)
                self.assertLess(2*(e*64+src)+slot,1152)
        for src in range(64):
            self.assertEqual(sum(e%9==0 for e in d.routes_cache[src]),64*(1+(src%3==0)))

    def test_split_owners(self):
        # Shards count contributions, not rows. No holes or duplicate rows.
        for nr in (0,8,12,16,20,24,28):
            for e in range(9):
                owners=range(32) if not nr or e>=2 else (range(nr) if e==0 else range(nr,32))
                shards=[0]*4
                rows=[]
                n=85+(e<3)
                for owner,core in enumerate(owners):
                    shards[core%4]+=1
                    rows += [(j*(3 if n==86 else 2))%n for j in range(owner,n,len(owners))]
                self.assertEqual(shards,[len(owners)//4]*4)
                self.assertEqual(sorted(rows),list(range(n)))

    def test_split_peer_assignment(self):
        rows=[0,0]
        for rank in range(64):
            pairs=[(tx,dst) for tx in range(16) for dst in range(tx,64,16)]
            self.assertEqual(sorted(d for tx,d in pairs),list(range(64)))
            for tx,dst in pairs:
                self.assertEqual(tx,dst%16)
                if rank//8!=dst//8:rows[int(tx%4==rank%4)]+=1+(rank%3==0)
            self.assertEqual(sum(dst//32!=rank//32 for tx,dst in pairs),32)
        self.assertEqual(rows,[3612,1204])
        self.assertLess(131072+16*4096,d.SRC)
        self.assertLess(10000000+128*7424,16*1024**2)
        self.assertLess(d.BOX+128*7424,10000000)

    def test_rank_and_round_quantiles(self):
        def record(e0, end):
            seq=[e0]+[end]*8
            return dict(ready=seq,meta=[1]*9,first=[2]*9,last=seq,submit=seq,
                        end=end,span=end-2,skew=0,wqes=0)
        samples=[[record(3,12)]*63+[record(7,20)], [record(4,14)]*63+[record(9,22)]]
        s=d.summary(samples)
        self.assertEqual(s['ready_max64'][0],[8,8.9])
        self.assertEqual(s['ready'][0],[4,4])
        self.assertEqual(s['all_ready'],[21,21.9])
        self.assertEqual(s['slowest_bw'],d.pair([d.CROSS/18000,d.CROSS/20000]))
        self.assertNotEqual(s['end_to_end_bw'],s['slowest_bw'])

    def test_trace(self):
        t=[[[0]*12 for e in range(9)] for block in range(64)]
        for e in range(9):
            t[e*2][0][2:4]=[5000,11000+e*1000]
            for owner in range(32):
                rec=t[owner*2+1][e]
                rec[2:8]=[6000,7000,8000,9000,10000,2+int(owner<21+(e<3))]
        al=dict(reference_cycle=1000,offset_cycles=0,release_skew_cycles=10)
        self.assertTrue(d.decode(t,al,0,0,True)['valid'])
        self.assertEqual(d.decode(t,al,0,0,True)['end'],18)
        self.assertFalse(d.decode(t,al,1,0,False)['valid'])
        self.assertFalse(d.decode(t,al,0,1,False)['valid'])
        t[1][0][7]-=1
        self.assertFalse(d.decode(t,al,0,0,False)['valid'])

if __name__=='__main__':
    unittest.main()
