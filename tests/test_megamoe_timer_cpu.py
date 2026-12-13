import ast
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'timer.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.TIMER_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1, tile=0, rows=1, n=0, phase=0, pairs=0, urma=False, shared=False):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in timer.WORK_FAMILIES:
            tag = timer.WORK_TAG_BASE + (lane // 3) * timer.WORK_TAGS_PER_CORE + timer.WORK_FAMILIES.index(family) * timer.MAX_DYNAMIC_ITER
            self.data[tag] = tile | n << 24 | rows << 40 | phase << 50 | pairs << 52 | int(urma) << 56
        if family in timer.OBS_FAMILIES:
            group = (lane // 3) * len(timer.OBS_FAMILIES) + timer.OBS_FAMILIES.index(family)
            self.data[timer.OBS_TAG_BASE + group * timer.MAX_DYNAMIC_ITER] = ((tile + 1) << 1) | shared
        if family in timer.TAG_FAMILIES:
            tag = timer.N_TIMING_COUNT_END + lane * timer.TAGS_PER_CORE + timer.TAG_FAMILIES.index(family) * timer.MAX_TAGGED_ITER
            self.data[tag] = (tile + 1) * 2 + rows - 1


class TimerTests(unittest.TestCase):
    def test_ep64_count_wave_checkpoints_and_packed_sender_clock(self):
        raw = Raw()
        raw.data[timer.M0_DISPATCH_PROBE_ENABLE] = 2
        raw.data[timer.COUNTERS_PER_CORE + 2] = 1600
        raw.data[timer.COUNTERS_PER_CORE + 3] = 5000
        simt = timer.N_TIMING_COUNTER + timer.DYNAMIC_ITER_PER_CORE + len(timer.DYNAMIC_NAMES)
        for index, value in enumerate((20000, 20100, 20200, 20300, 20400, 21000, 21200, 21400)):
            raw.data[simt + index] = value
        base = timer.M0_METADATA_DETAIL_BASE
        for wave, slow_lane in enumerate((7, 28)):
            poll = 20400 + wave * 500
            reads = [poll + 60] * 32
            reads[slow_lane] += 10
            words = [poll, poll + 110, poll + 140, *reads, *(read + 15 for read in reads)]
            for index, value in enumerate(words):
                raw.data[base + wave * timer.M0_WAVE_WORDS + index] = value
        for index, value in enumerate((1670, 1800, 1820, 1900, 1920)):
            raw.data[base + timer.M0_PACKET_OFFSET + index] = value
        events = timer._decode(raw, 0)[1]
        event = next(row for row in events if row[3] == timer.M0_METADATA_SIMT)
        args = event[9]
        self.assertEqual(args['count_w0_last_src_rank'], 7)
        self.assertEqual(args['count_w1_last_src_rank'], 60)
        self.assertEqual(args['count_w1_last_local_store_cycle'], 20985)
        self.assertEqual(args['packed_receive_call_submitted_cycle'], 1920)
        alignment = dict(reference_cycle=900, offset_cycles=100, release_cycle=910, release_skew_cycles=1)
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_head_trace_verify', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        raw.event(0, 'AIC_GMM1_ISSUE', 3000, 3100)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory, clock_alignment=alignment)
            summary = runner.read_trace(Path(directory), rank=0, clock_align=True, head_mode=2)
        self.assertEqual(summary['w0_poll_to_last_read_cycles'], 70)
        self.assertEqual(summary['w1_last_src_rank'], 60)
        self.assertAlmostEqual(summary['first_routed_gmm1_us'], 2.19)
        raw.data[base + 3] = 0
        with self.assertRaisesRegex(ValueError, 'invalid SIMT Count wave 0'):
            timer._decode(raw, 0)
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 13
        args = next(row[9] for row in timer._decode(raw, 0)[1] if row[3] == timer.M0_METADATA_SIMT)
        self.assertNotIn('count_w0_last_src_rank', args)

    def test_head_trace_summary_takes_each_launch_slowest_rank(self):
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('head_ep64_runner', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        rows = [dict(sample=sample, rank=rank, first_routed_gmm1_us=first, kernel_us=kernel)
                for sample, rank, first, kernel in ((0, 0, 21, 76), (0, 1, 23, 75),
                                                    (1, 0, 20, 74), (1, 1, 19, 72))]
        summary = runner.summarize_head_trace(rows)
        self.assertEqual(summary['first_routed_gmm1_us']['p50'], 21.5)
        self.assertEqual(summary['kernel_us']['p95'], 75.9)

    def test_timer_off_measurement_requires_correct_mode_and_common_clock(self):
        import shutil
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_timer_off', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=0, measure_timer=True, clock_align=1, low_latency=1, routing='balanced')
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            case.mkdir(parents=True)
            for rank in range(2):
                with (case / f'rank{rank:04d}_msprof.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['iteration', 'duration_us'])
                    writer.writerows((i, 10. + i + rank) for i in range(1, 31))
                clocks = dict(timer=0, clock_align=True,
                              samples=[dict(reference_cycle=1000+i) for i in range(30)])
                (case / f'rank{rank:04d}_clock_samples.json').write_text(json.dumps(clocks))
            def verify():
                archived = output / 'msprof_json'
                if archived.exists():
                    shutil.rmtree(archived)
                for rank in range(2):
                    exported = case / f'rank{rank:04d}_msprof'
                    exported.mkdir(exist_ok=True)
                    (exported / 'msprof_fixture.json').write_text('{"traceEvents": []}')
                runner.verify(args, output)

            verify()
            measured = json.loads((output / 'kernel_distributions.json').read_text())[0]
            self.assertEqual(measured['timer'], 0)
            self.assertEqual(measured['rank_range_us']['p50'], 1.)
            path = case / 'rank0001_clock_samples.json'
            clocks['timer'] = 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'configuration mismatch'):
                verify()
            clocks['timer'] = 0
            clocks['samples'][0]['reference_cycle'] += 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'clock reference mismatch'):
                verify()

    def test_rank_range_uses_matching_iterations(self):
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_runner', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        result = runner.summarize_rank_samples([[10., 100.], [20., 102.], [13., 99.]])
        self.assertEqual([r['range_us'] for r in result['iterations']], [10., 3.])
        self.assertEqual(result['rank_range_us']['p50'], 6.5)
        self.assertEqual(result['slowest_rank_us']['p50'], 61.)
        self.assertEqual([r['slowest_rank'] for r in result['iterations']], [1, 1])

    def test_fused_clock_callback_follows_timer_reset_without_double_alignment(self):
        from contextlib import contextmanager
        from types import MethodType, SimpleNamespace
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'MegaMoECase')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run_fused')
        events = []
        backends = []
        class Clock:
            @contextmanager
            def launch(self, _operation):
                events.append('context')
                yield {}, lambda: events.append('sleep')
                events.append('validated')
        def native(*_args, **kwargs):
            backends.append(kwargs['combine_urma'])
            if kwargs['before_launch'] is not None:
                kwargs['before_launch']()
            events.append('kernel')
        scope = dict(deep_gemm=SimpleNamespace(fp8_fp4_mega_moe=native))
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'run_fused', 'exec'), scope)
        case = SimpleNamespace(clock_align=Clock(), y=object(), rms_weight=None, rms_eps=None,
                               transformed_l1_weights=None, transformed_l2_weights=None,
                               transformed_shared_l1_weights=None, transformed_shared_l2_weights=None,
                               buffer=None, activation_clamp=10, combine_urma=False, head_trace_mode=0)
        case.run_fused = MethodType(scope['run_fused'], case)
        buffer = SimpleNamespace(zero_=lambda: events.append('zero'))
        self.assertIs(case.run_fused(timer=buffer, combine_urma=True), case.y)
        self.assertEqual(events, ['context', 'zero', 'sleep', 'kernel', 'validated'])
        events.clear()
        case.run_fused(before_launch=lambda: events.append('supplied'))
        self.assertEqual(events, ['supplied', 'kernel'])
        events.clear()
        case.clock_align = None
        case.run_fused()
        self.assertEqual(events, ['kernel'])
        self.assertEqual(backends, [True, False, False])

    def test_clock_offset_uses_minimum_valid_rtt(self):
        source = TIMER_MODULE.with_name('clock_align.py').read_text(encoding='utf-8')
        function = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'estimate_offset')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'estimate_offset', 'exec'), scope)
        self.assertEqual(scope['estimate_offset']([(100, 220, 230, 120), (200, 306, 308, 210)]), (102, 4))
        self.assertEqual(scope['estimate_offset']([(200, 100, 104, 210)]), (-103, 3))
        self.assertIsNone(scope['estimate_offset']([(100, 200, 210, 120), (0, 0, 0, 0)]))

    def test_native_trace_supports_shared_clock_reference(self):
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(Raw(), directory, clock_alignment=alignment), 96)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
        self.assertEqual(trace['metadata']['clock_alignment'], alignment)
        first = next(e for e in trace['traceEvents'] if e['ph'] in ('X', 'i'))
        self.assertEqual((first['ts'], first['args']['duration_us']), (.2, 5.))

    def test_runner_accepts_trace_with_clock_alignment(self):
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_v4', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=1, measure_timer=False, clock_align=1, low_latency=1, routing='balanced',
                               head_trace_mode=0, head_trace_samples=1)
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            for rank in range(2):
                timer.export_trace(Raw(), case, rank=rank, clock_alignment=alignment)
            runner.verify(args, output)
            summary = json.loads((output / 'timer_summary.json').read_text())
            self.assertEqual([row['kernel_us'] for row in summary], [5., 5.])
            self.assertTrue(all(row['clock_alignment'] == alignment for row in summary))

    def test_flash_ep64_simulation_routes_balance_across_ep8(self):
        # Load just the pure routing function; the benchmark module imports torch_npu.
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'balanced_route_ids')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'balanced_route_ids', 'exec'), scope)
        generate = scope['balanced_route_ids']
        for bs in (32, 64, 94, 128, 256, 512, 1024, 4096):
            with self.subTest(bs=bs):
                counts = Counter()
                for rank in range(8):
                    rows = generate(bs, 6, 48, 8, rank)
                    self.assertEqual(len(rows), bs)
                    self.assertTrue(all(len(set(row)) == len(row) == 6 for row in rows))
                    counts.update(expert for row in rows for expert in row)
                self.assertEqual(counts, Counter({expert: bs for expert in range(48)}))

    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(0, 'AIC_GMM1_WAIT', 3800, 4100, tile=7)
        raw.event(3, 'AIC_GMM1_WAIT', 3900, 4200, tile=7)
        raw.event(3, 'AIC_GMM2_WAIT', 3300, 4000, tile=6)
        raw.event(6, 'AIC_GMM2_WAIT', 2000, 2100, tile=0, shared=True)
        raw.data[4], raw.data[5] = 1050, 1100  # Fixed AIC_METADATA_WAIT.
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_SYNC', 3800, 3870, tile=7)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 3250, 3900, tile=7, rows=8, pairs=2)
        raw.event(2, 'AIV_SWIGLU_TILE', 3300, 3700, tile=6, n=13, rows=256)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1700, 2000, tile=0, n=1, rows=17)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        raw.event(5, 'AIV_COMBINE_BLOCK', 3550, 5100, tile=4, phase=2, rows=3)
        raw.event(5, 'AIV_COMBINE_MTE_DRAIN', 5100, 5200)
        raw.event(5, 'AIV_COMBINE_URMA_SEND', 3100, 3450)
        raw.event(5, 'AIV_COMBINE_CQE_WAIT', 5000, 5400)
        with TemporaryDirectory() as directory:
            count = timer.export_trace(raw, directory, 12)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(count, len(rows))
        self.assertEqual(result['metadata']['raw_event_count'], count)
        self.assertEqual(result['metadata']['kernel_span_us'], 5)
        tracks = [e for e in result['traceEvents'] if e['name'] == 'thread_name']
        self.assertEqual([e['tid'] for e in tracks], list(range(192)))
        self.assertEqual([e['args']['name'] for e in tracks[:5]],
                         ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1_Dispatch',
                          'group_00_AIV_1_SwiGLU', 'group_00_AIV_1_Combine'])
        order = [e['args']['sort_index'] for e in result['traceEvents'] if e['name'] == 'thread_sort_index']
        self.assertEqual(order, list(range(192)))
        events = [e for e in result['traceEvents'] if e['ph'] in ('X', 'i')]
        self.assertEqual(result['metadata']['visible_event_count'], len(events))
        self.assertFalse(any('_WAIT' in e['name'] for e in events if e['tid'] % 6 == 0))
        self.assertEqual({r['family'] for r in rows if r['lane'] == 'AIC' and r['family'].endswith('_WAIT')},
                         {'AIC_METADATA_WAIT', 'AIC_GMM1_WAIT', 'AIC_GMM2_WAIT'})
        by_name = {e['name']: e for e in events}
        self.assertNotIn('AIV1_SCHED_POLL_0', by_name)
        dispatch = by_name['AIV_DISPATCH_BLOCK_0']
        self.assertEqual((dispatch['tid'], dispatch['ts'], dispatch['dur']), (2, 2.25, 0.62))
        self.assertEqual((dispatch['args']['m_block'], dispatch['args']['dispatch_pairs']), (7, 2))
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['args']['n_block'], 13)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['tid'], 3)
        combine = by_name['AIV_COMBINE_BLOCK_0']
        self.assertEqual((combine['tid'], combine['args']['pass_id'], combine['args']['completion']), (10, 2, 'AIV1_mte_row_stores_submitted'))

        self.assertEqual(combine['dur'], 1.55)
        self.assertEqual(dispatch['args']['producer_end_cycle'], 3900)
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['dur'], 0.4)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['dur'], 0.3)
        self.assertEqual(by_name['AIV_COMBINE_URMA_SEND_0']['dur'], 0.35)
        self.assertEqual(by_name['AIV_COMBINE_CQE_WAIT_0']['tid'], 11)

    def test_mte_uses_only_the_senders_own_covering_window(self):
        raw = Raw()
        for lane, end, local_progress in ((2, 4520, False), (5, 4200, False), (8, 4400, True)):
            raw.event(lane, 'AIV_COMBINE_MTE_PREFIX', 4000, end, tile=8, shared=local_progress)
            raw.event(lane, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        raw.event(11, 'AIV_COMBINE_MTE_PREFIX', 2000, 2500, tile=4)
        raw.event(11, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        blocks = [e for e in timer._decode(raw, 0)[1] if e[3] == 'AIV_COMBINE_BLOCK']
        self.assertEqual([e[6] for e in blocks], [4520, 4200, 4400, 3400])
        self.assertEqual(blocks[2][9]['completion'], 'AIV1_combine_sent_submitted')
        self.assertEqual(blocks[3][9]['completion'], 'AIV1_mte_row_stores_submitted')

    def test_swiglu_ends_on_its_own_lane_without_a_gmm2_observation(self):
        raw = Raw()
        raw.event(2, 'AIV_SWIGLU_TILE', 1500, 1800, tile=0, n=0)
        raw.event(5, 'AIV_SWIGLU_TILE', 1520, 1920, tile=0, n=1)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 2000, 2290, tile=0)
        events = [e for e in timer._decode(raw, 0)[1] if 'SWIGLU_TILE' in e[3]]
        self.assertEqual(sorted(e[6] for e in events), [1800, 1920, 2290])
        for event in events:
            self.assertEqual(event[6], event[9]['producer_end_cycle'])
            self.assertEqual(event[9]['completion'], 'AIV1_linear1_ready_submitted')

    def test_mixed_dispatch_passes_share_the_cores_publication_beyond_early_tags(self):
        args = dict(m_block=300)
        events = [(0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 0, 1000, 1100, 300, 1, dict(args, pass_id=0)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 1, 2100, 2310, 300, 1, dict(args, pass_id=1)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2260, 2300, None, None, {}),
                  (0, 1, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2560, 2600, None, None, {})]
        timer._resolve_publications(events)
        self.assertEqual([e[6] for e in events[:2]], [2300, 2300])

    def test_dispatch_requires_its_own_publication(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1500, 1800, tile=0)
        raw.event(5, 'AIV_DISPATCH_SYNC', 1600, 1700, tile=0)
        raw.event(0, 'AIC_GMM1_WAIT', 1800, 2000, tile=0)
        with self.assertRaisesRegex(ValueError, 'AIV1_dispatched_submitted'):
            timer.decode(raw)

    def test_legacy_dispatch_keeps_issue_semantics(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V4_BUFFER_SIZE
        raw = Legacy()
        raw.data.clear()
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.V8_COUNTERS_PER_CORE
            raw.data[base], raw.data[base + 1] = 1000, 6000
            raw.data[base + timer.V8_COUNTERS_PER_CORE - 1] = 4
        raw.data[timer.V8_COUNTERS_PER_CORE * timer.N_CORE_COUNT + 2 * timer.DYNAMIC_ITER_PER_CORE + 1] = 1
        offset = 2 * timer.V8_COUNTERS_PER_CORE + 2 * (len(timer.FIXED_NAMES) + timer.MAX_DYNAMIC_ITER)
        raw.data[offset], raw.data[offset + 1] = 1200, 1600
        raw.data[timer.OLD_COUNT_END + 9 * timer.MAX_TAGGED_ITER] = 17
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(result['metadata']['timer_protocol'], 4)
        issue = next(e for e in result['traceEvents'] if e['name'] == 'AIV_DISPATCH_ISSUE_0')
        self.assertEqual((issue['tid'], issue['cat'], issue['args']['dispatch_rows']), (2, 'issue', 2))

    def test_v8_combine_preserves_cq_completion(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V8_BUFFER_SIZE

        raw = Legacy()
        raw.data.clear()
        stride = timer.V8_COUNTERS_PER_CORE
        for lane in range(timer.N_CORE_COUNT):
            base = lane * stride
            raw.data[base], raw.data[base + 1], raw.data[base + stride - 1] = 1000, 6000, 8
        family = timer.DYNAMIC_NAMES_V8.index('AIV_COMBINE_BLOCK')
        raw.data[timer.N_CORE_COUNT * stride + 2 * timer.DYNAMIC_ITER_PER_CORE + family] = 1
        slot = 2 * stride + 2 * (len(timer.FIXED_NAMES) + family * timer.MAX_DYNAMIC_ITER)
        raw.data[slot], raw.data[slot + 1] = 1100, 1600
        tag = timer.OLD_COUNT_END + timer.N_CORE_COUNT * timer.TAGS_PER_CORE + 3 * timer.MAX_DYNAMIC_ITER
        raw.data[tag] = (1 << 56) | (2 << 40) | 5
        version, events = timer._decode(raw, 0)
        self.assertEqual(version, 8)
        self.assertEqual(next(e for e in events if e[3] == 'AIV_COMBINE_BLOCK')[9]['completion'], 'CQ+MTE3')

    def test_m0_dispatch_observations_remain_compatible_with_v11(self):
        raw = Raw()
        obs_base = timer.N_TIMING_COUNTER + 2 * timer.DYNAMIC_ITER_PER_CORE + len(timer.DYNAMIC_NAMES)
        raw.data[obs_base], raw.data[obs_base + 1] = 2200, 2350
        events = [row for row in timer.decode(raw) if row[3] in timer.M0_DISPATCH_OBS]
        self.assertEqual([(row[1], row[3], row[5], row[7]) for row in events],
                         [(0, timer.M0_DISPATCH_OBS[0], 2200, 0), (0, timer.M0_DISPATCH_OBS[1], 2350, 0)])
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 11
        self.assertEqual([row for row in timer.decode(raw) if row[3] in timer.M0_DISPATCH_OBS], events)
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 10
        self.assertFalse(any(row[3] in timer.M0_DISPATCH_OBS for row in timer.decode(raw)))

    def test_m0_passive_head_export_keeps_simt_and_scalar_clocks_separate(self):
        raw = Raw()
        raw.data[timer.M0_DISPATCH_PROBE_ENABLE] = 2
        scalar_meta = timer.COUNTERS_PER_CORE + 2 * timer.FIXED_NAMES.index('AIV_METADATA')
        raw.data[scalar_meta], raw.data[scalar_meta + 1] = 1100, 2300
        simt_base = timer.N_TIMING_COUNTER + timer.DYNAMIC_ITER_PER_CORE + len(timer.DYNAMIC_NAMES)
        simt = [20_000 + i * 55 for i in range(len(timer.M0_SIMT_FIELDS))]
        raw.data.update({simt_base + i: value for i, value in enumerate(simt)})
        aiv1_head = timer.N_TIMING_COUNTER + 2 * timer.DYNAMIC_ITER_PER_CORE + timer.M0_DISPATCH_HEAD_OFFSET
        raw.data.update({aiv1_head + i: value for i, value in enumerate((2100, 2500, 2600, (7 << 32) | 1))})
        raw.event(2, 'AIV_DISPATCH_WAIT', 2200, 2400)
        with TemporaryDirectory() as path:
            timer.export_trace(raw, path)
            exported = json.loads((Path(path) / 'rank0000_timer.json').read_text())
            events = {e['name']: e for e in exported['traceEvents']}
            self.assertEqual(events[timer.M0_METADATA_SIMT]['ts'], 1.3)
            self.assertEqual(events[timer.M0_METADATA_SIMT]['args']['simt_start_cycle'], 20_000)
            self.assertEqual(events[timer.M0_DMA_SUBMIT]['args']['src_rank'], 7)
            self.assertEqual(events[timer.M0_DMA_SUBMIT]['dur'], 0.1)
            self.assertIn('AIV_DISPATCH_WAIT_0', events)
        raw.data[timer.M0_DISPATCH_PROBE_ENABLE] = 0
        self.assertFalse(any(row[3] in (timer.M0_PREFIX_OBS, timer.M0_DMA_SUBMIT, timer.M0_METADATA_SIMT)
                             for row in timer.decode(raw)))

    def test_simt_head_decodes_negative_clock_values_and_signed_wrap(self):
        raw = Raw()
        raw.data[timer.M0_DISPATCH_PROBE_ENABLE] = 2
        scalar_meta = timer.COUNTERS_PER_CORE + 2 * timer.FIXED_NAMES.index('AIV_METADATA')
        raw.data[scalar_meta], raw.data[scalar_meta + 1] = 1100, 2300
        simt_base = timer.N_TIMING_COUNTER + timer.DYNAMIC_ITER_PER_CORE + len(timer.DYNAMIC_NAMES)
        for start in (-162455324211179411, (1 << 63) - 30):
            times = [start + i * 55 for i in range(len(timer.M0_SIMT_FIELDS))]
            raw.data.update({simt_base + i: (value + (1 << 63)) % (1 << 64) - (1 << 63)
                             for i, value in enumerate(times)})
            _, events = timer._decode(raw, 2)
            event = next(row for row in events if row[3] == timer.M0_METADATA_SIMT)
            self.assertEqual([event[9][key] for key in timer.M0_SIMT_FIELDS], times)

    def test_v13_prefix_bootstrap_keeps_native_lookup_paths_distinct(self):
        raw = Raw()
        raw.data[timer.M0_DISPATCH_PROBE_ENABLE] = 2
        aiv1_head = timer.N_TIMING_COUNTER + 5 * timer.DYNAMIC_ITER_PER_CORE + timer.M0_DISPATCH_HEAD_OFFSET
        raw.data.update({aiv1_head + i: value for i, value in enumerate((2100, 2500, 2600, 7 << 32))})
        aic_reserved = timer.N_TIMING_COUNTER + 3 * timer.DYNAMIC_ITER_PER_CORE + timer.M0_PREFIX_HEAD_OFFSET
        raw.data.update({aic_reserved + i: value for i, value in enumerate((1100, 1400, 1410, 1415, 1500, 2000, 0))})

        def prefix_events():
            families = (*timer.M0_PREFIX_HEAD_SPANS, *timer.M0_PREFIX_HEAD_POINTS)
            found = {row[3]: row for row in timer.decode(raw) if row[3] in families}
            self.assertTrue(all(row[1:3] == (1, 'AIV1') and row[7] == 0 for row in found.values()))
            return found

        events = prefix_events()
        self.assertEqual(events[timer.M0_PREFIX_HEAD_SPANS[0]][5:7], (1100, 1400))
        self.assertEqual(events[timer.M0_PREFIX_HEAD_SPANS[1]][5:7], (1410, 1415))
        self.assertEqual(events[timer.M0_PREFIX_HEAD_POINTS[0]][5], 1500)
        self.assertEqual(events[timer.M0_PREFIX_HEAD_POINTS[1]][5], 2000)
        self.assertNotIn(timer.M0_PREFIX_HEAD_POINTS[2], events)
        raw.data[aic_reserved + 5], raw.data[aic_reserved + 6] = 0, 1490
        events = prefix_events()
        self.assertNotIn(timer.M0_PREFIX_HEAD_POINTS[1], events)
        self.assertEqual(events[timer.M0_PREFIX_HEAD_POINTS[2]][5], 1490)
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 12
        self.assertFalse(prefix_events())
        self.assertTrue(any(row[3] == timer.M0_PREFIX_OBS for row in timer.decode(raw)))

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_BLOCK', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)

    def test_dispatch_capture_rejects_missing_tile_tag(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_WAIT', 1600, 1800)
        raw.data[timer.N_TIMING_COUNT_END + 2 * timer.TAGS_PER_CORE] = 0
        with self.assertRaisesRegex(ValueError, 'invalid .* tile tag'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
