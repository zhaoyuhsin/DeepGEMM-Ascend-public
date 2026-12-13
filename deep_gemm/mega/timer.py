"""Allocate and decode native MegaMoE traces. The decoder does not require torch."""

import argparse
from array import array
from bisect import bisect_right
import csv
import json
from pathlib import Path
import sys


# Keep in sync with include/deep_gemm/mega_moe_timer.hpp.
TIMER_PROTOCOL_VERSION = 16
FIXED_NAMES = [
    'KERNEL_TIMING', 'AIV_METADATA', 'AIC_METADATA_WAIT', 'AIC_END_SYNC',
    'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL',
]
DYNAMIC_NAMES_V4 = [
    'AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC',
    'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE', 'AIC_GMM1_WAIT',
    'AIC_GMM2_WAIT', 'AIC_GMM1_ISSUE', 'AIC_GMM2_ISSUE', 'AIC_SHARED_GMM1_ISSUE',
    'AIC_SHARED_GMM2_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE',
    'AIV_COMBINE_WAIT', 'AIV_SHARED_GMM2_WAIT', 'AIV_COMBINE_ISSUE', 'AIV_REDUCE_ISSUE',
    'AIV1_SCHED_POLL',
]
WORK_FAMILIES = ('AIV_DISPATCH_BLOCK', 'AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE', 'AIV_COMBINE_BLOCK')
LEGACY_ISSUES = ('AIV_DISPATCH_ISSUE', 'AIV_SWIGLU_ISSUE', 'AIV_SHARED_SWIGLU_ISSUE', 'AIV_COMBINE_ISSUE')
_REPLACEMENTS = dict(zip(LEGACY_ISSUES, WORK_FAMILIES))
DYNAMIC_NAMES_V8 = [_REPLACEMENTS.get(name, name) for name in DYNAMIC_NAMES_V4]
DYNAMIC_NAMES = DYNAMIC_NAMES_V8 + ['AIV_COMBINE_URMA_SEND', 'AIV_COMBINE_CQE_WAIT',
                                    'AIV_COMBINE_MTE_PREFIX', 'AIV_COMBINE_MTE_DRAIN']
OBS_FAMILIES = ('AIC_GMM1_WAIT', 'AIC_GMM2_WAIT', 'AIV_COMBINE_MTE_PREFIX')
M0_DISPATCH_OBS = ('AIV_DISPATCH_M0_PAYLOAD_OBSERVED', 'AIV_DISPATCH_M0_ATOMIC_OBSERVED')
M0_PREFIX_OBS = 'AIV_DISPATCH_M0_PREFIX_OBSERVED'
M0_PREFIX_HEAD_SPANS = ('AIV_DISPATCH_M0_JETTY_INIT', 'AIV_DISPATCH_M0_PEER_OFFSETS_WAIT')
M0_PREFIX_HEAD_POINTS = ('AIV_DISPATCH_M0_PREFIX_FIRST_ATTEMPT', 'AIV_DISPATCH_M0_PREFIX_FLAG_OBSERVED',
                         'AIV_DISPATCH_M0_OWN_METADATA_COMPLETE')
M0_DMA_SUBMIT = 'AIV_DISPATCH_M0_DMA_SUBMIT'
M0_METADATA_SIMT = 'AIV_METADATA_M0_SIMT'
M0_SIMT_FIELDS = ('simt_start_cycle', 'simt_prep_done_cycle', 'simt_count_issued_cycle',
                  'simt_route_issued_cycle', 'simt_count_poll_start_cycle', 'simt_counts_seen_cycle',
                  'simt_prefix_issued_cycle', 'simt_end_cycle')
M0_WAVE_FIELDS = ('poll_begin_cycle', 'last_count_read_cycle', 'last_local_store_cycle',
                  'nonempty_reduced_cycle', 'prefix_scan_done_cycle', 'last_src_rank')
M0_WAVE_COLUMNS = tuple(f'count_w{wave}_{name}' for wave in range(2) for name in M0_WAVE_FIELDS)
M0_PACKET_FIELDS = ('packed_prepare_begin_cycle', 'packed_prepare_observed_cycle',
                    'packed_submit_begin_cycle', 'packed_submit_end_cycle', 'packed_receive_call_submitted_cycle')
MAX_DYNAMIC_ITER = 8192
N_CORE_COUNT = 96


def _counter_stride(families):
    return ((len(FIXED_NAMES) + len(families) * MAX_DYNAMIC_ITER) * 2 + 15) // 16 * 16


COUNTERS_PER_CORE = _counter_stride(DYNAMIC_NAMES)
V8_COUNTERS_PER_CORE = _counter_stride(DYNAMIC_NAMES_V8)
DYNAMIC_ITER_PER_CORE = (len(DYNAMIC_NAMES) + 15) // 16 * 16
N_TIMING_COUNTER = N_CORE_COUNT * COUNTERS_PER_CORE
M0_DISPATCH_PROBE_ENABLE = N_TIMING_COUNTER + len(DYNAMIC_NAMES) + 2
M0_DISPATCH_HEAD_OFFSET = len(DYNAMIC_NAMES) + 3
M0_PREFIX_HEAD_OFFSET = M0_DISPATCH_HEAD_OFFSET
N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
MAX_TAGGED_ITER = 256
TAG_FAMILIES_V4 = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_ISSUE', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAG_FAMILIES = ('AIV_DISPATCH_WAIT', 'AIV_DISPATCH_SYNC', 'AIC_GMM1_ISSUE')
TAGS_PER_CORE = len(TAG_FAMILIES) * MAX_TAGGED_ITER
M0_METADATA_DETAIL_BASE = N_TIMING_COUNT_END + TAGS_PER_CORE
M0_WAVE_WORDS = 3 + 2 * 32
M0_PACKET_OFFSET = 2 * M0_WAVE_WORDS
OLD_COUNT_END = N_CORE_COUNT * (V8_COUNTERS_PER_CORE + DYNAMIC_ITER_PER_CORE)
V4_BUFFER_SIZE = OLD_COUNT_END + N_CORE_COUNT * len(TAG_FAMILIES_V4) * MAX_TAGGED_ITER
WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE
WORK_TAGS_PER_CORE = len(WORK_FAMILIES) * MAX_DYNAMIC_ITER
V8_BUFFER_SIZE = OLD_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
OBS_TAG_BASE = WORK_TAG_BASE + (N_CORE_COUNT // 3) * WORK_TAGS_PER_CORE
TOTAL_BUFFER_SIZE = OBS_TAG_BASE + (N_CORE_COUNT // 3) * len(OBS_FAMILIES) * MAX_DYNAMIC_ITER
VERSION_OFFSET = COUNTERS_PER_CORE - 1
CYCLES_PER_US = 1000  # asc_get_system_cycle uses the 1 GHz system counter.

LANES = ('AIC', 'AIV0', 'AIV1')
TRACKS = ('AIC_0', 'AIV_0', 'AIV_1_Dispatch', 'AIV_1_SwiGLU', 'AIV_1_Combine')
WORK_TRACK = dict(zip(WORK_FAMILIES, (2, 3, 3, 4)))
WORK_TRACK.update(AIV_COMBINE_URMA_SEND=4, AIV_COMBINE_CQE_WAIT=5)
WORK_TRACK.update(dict.fromkeys(M0_DISPATCH_OBS, 2))
WORK_TRACK.update({M0_PREFIX_OBS: 2, M0_DMA_SUBMIT: 2})
WORK_TRACK.update(dict.fromkeys((*M0_PREFIX_HEAD_SPANS, *M0_PREFIX_HEAD_POINTS), 2))
AIV0_ONLY = {'AIV_METADATA', 'AIV_GMM1_PROLOGUE_ISSUE', 'AIV_GMM2_PROLOGUE_ISSUE'}
AIV_BOTH = {'AIV_REDUCE_ISSUE', 'AIV_FINAL_CROSS_RANK_WAIT', 'AIV_OUTPUT_SYNC', 'AIV_FINAL_REDUCE_POLL'}
ENVELOPES = {'KERNEL_TIMING', 'AIV1_SCHED_POLL', 'AIV_FINAL_REDUCE_POLL'}


def allocate_timer(device):
    import torch

    return torch.zeros(TOTAL_BUFFER_SIZE, dtype=torch.int64, device=device)


def category(family):
    if family in (*M0_DISPATCH_OBS, M0_PREFIX_OBS, M0_METADATA_SIMT, *M0_PREFIX_HEAD_POINTS):
        return 'diagnostic_observation'
    if family == M0_DMA_SUBMIT:
        return 'issue'
    if family in WORK_FAMILIES:
        return 'completion'
    if family == 'AIV_COMBINE_MTE_PREFIX':
        return 'flag_publication'
    if family == 'AIV_COMBINE_MTE_DRAIN':
        return 'native_sync'
    if family == 'AIV_COMBINE_URMA_SEND' or family.endswith('_ISSUE'):
        return 'issue'
    if family.endswith('_WAIT'):
        return 'native_wait'
    if family.endswith('_SYNC'):
        return 'native_sync'
    if family.endswith('_POLL'):
        return 'poll_envelope'
    return 'scalar_envelope'


def _work_tag(raw, core, family, index, base, protocol):
    pos = base + core * WORK_TAGS_PER_CORE + WORK_FAMILIES.index(family) * MAX_DYNAMIC_ITER + index
    tag = int(raw[pos])
    block, n = tag & 0xffffff, (tag >> 24) & 0xffff
    rows, phase, pairs = (tag >> 40) & 0x3ff, (tag >> 50) & 3, (tag >> 52) & 15
    urma = (tag >> 56) & 1
    if tag >> 57 or (protocol >= 10 and urma) or not 1 <= rows <= 256 or pairs * 2 > rows:
        raise ValueError(f'invalid {family}[{index}] work tag {tag}')
    args = dict(m_block=block, rows=rows)
    if family in ('AIV_SWIGLU_TILE', 'AIV_SHARED_SWIGLU_TILE'):
        args['n_block'] = n
    else:
        args['pass_id'] = phase
        if family == 'AIV_DISPATCH_BLOCK':
            args['dispatch_pairs'] = pairs
        elif protocol == 8:
            args['completion'] = 'CQ+MTE3' if urma else 'MTE3'
    return args


def _decode(raw, rank):
    if len(raw) == TOTAL_BUFFER_SIZE:
        protocol = int(raw[VERSION_OFFSET])
        if protocol not in (10, 11, 12, 13, TIMER_PROTOCOL_VERSION):
            raise ValueError(f'rank {rank}: unsupported timer version {protocol}')
    else:
        protocol = {V4_BUFFER_SIZE: 4, V8_BUFFER_SIZE: 8}.get(len(raw))
        if protocol is None:
            raise ValueError(f'rank {rank}: unsupported length {len(raw)} int64 values')
    dynamic = {4: DYNAMIC_NAMES_V4, 8: DYNAMIC_NAMES_V8}.get(protocol, DYNAMIC_NAMES)
    stride = _counter_stride(dynamic)
    counters_end = stride * N_CORE_COUNT
    count_end = counters_end + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE
    tags = TAG_FAMILIES_V4 if protocol == 4 else TAG_FAMILIES
    passive_head = protocol >= 12 and (int(raw[M0_DISPATCH_PROBE_ENABLE]) & 2) != 0
    events = []
    for lane in range(N_CORE_COUNT):
        core, lane_idx = divmod(lane, len(LANES))
        base = lane * stride
        count_base = counters_end + lane * DYNAMIC_ITER_PER_CORE
        version = int(raw[base + stride - 1])
        if version != protocol:
            raise ValueError(f'rank {rank} lane {lane}: timer version {version}, expected {protocol}; '
                             'check that the kernel finished and the wheel/JIT headers match the decoder')
        first, last = int(raw[base]), int(raw[base + 1])
        if not 0 < first <= last:
            raise ValueError(f'rank {rank} lane {lane}: invalid kernel clock range {first}, {last}')

        def record(family, index, slot, optional=False):
            start, end = int(raw[base + slot * 2]), int(raw[base + slot * 2 + 1])
            if optional and start == end == 0:
                return
            if not first <= start <= end <= last:
                raise ValueError(f'rank {rank} lane {lane}: invalid {family}[{index}] range {start}, {end}')
            if family.startswith('AIC_'):
                allowed = (0,)
            elif family in AIV0_ONLY:
                allowed = (1,)
            elif family in AIV_BOTH:
                allowed = (1, 2)
            elif family.startswith(('AIV_', 'AIV1_')):
                allowed = (2,)
            else:
                allowed = (0, 1, 2)
            if lane_idx not in allowed:
                raise ValueError(f'rank {rank} lane {lane}: unexpected event {family}')
            tile, rows = None, None
            args = {}
            if family in WORK_FAMILIES:
                args = _work_tag(raw, core, family, index, count_end + N_CORE_COUNT * TAGS_PER_CORE, protocol)
                if family != 'AIV_SHARED_SWIGLU_TILE':
                    tile = args['m_block']
                if family == 'AIV_DISPATCH_BLOCK':
                    rows = args['rows']
            elif protocol >= 10 and family in OBS_FAMILIES:
                pos = OBS_TAG_BASE + (core * len(OBS_FAMILIES) + OBS_FAMILIES.index(family)) * MAX_DYNAMIC_ITER
                tag = int(raw[pos + index])
                if tag < 2:
                    raise ValueError(f'rank {rank} lane {lane}: missing {family}[{index}] observation tag')
                if family == 'AIV_COMBINE_MTE_PREFIX':
                    args['block_end'] = (tag >> 1) - 1
                    if tag & 1:
                        args['local_progress'] = True
                else:
                    args.update(m_block=(tag >> 1) - 1, shared=bool(tag & 1))
            elif family in tags and 0 <= index < MAX_TAGGED_ITER:
                tag = int(raw[count_end + (lane * len(tags) + tags.index(family)) * MAX_TAGGED_ITER + index])
                if tag < 2 or (family != 'AIV_DISPATCH_ISSUE' and tag & 1):
                    raise ValueError(f'rank {rank} lane {lane}: missing or invalid {family}[{index}] tile tag {tag}')
                tile = (tag >> 1) - 1
                if family == 'AIV_DISPATCH_ISSUE':
                    rows = 1 + (tag & 1)
            events.append((rank, core, LANES[lane_idx], family, index, start, end, tile, rows, args))

        for slot, family in enumerate(FIXED_NAMES):
            record(family, -1, slot, optional=slot != 0)
        for event_type, family in enumerate(dynamic):
            count = int(raw[count_base + event_type])
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f'rank {rank} lane {lane}: {family} count {count} exceeds capacity '
                                 f'{MAX_DYNAMIC_ITER} or is invalid; refusing a truncated trace')
            offset = len(FIXED_NAMES) + event_type * MAX_DYNAMIC_ITER
            for index in range(count):
                record(family, index, offset + index)
        if protocol >= 11 and lane_idx == 2:
            obs_base = count_base + len(DYNAMIC_NAMES)
            payload, atomic = int(raw[obs_base]), int(raw[obs_base + 1])
            if payload or atomic:
                if not first <= payload <= atomic <= last:
                    raise ValueError(f'rank {rank} core {core}: invalid M0 observations {payload}, {atomic}')
                for family, cycle in zip(M0_DISPATCH_OBS, (payload, atomic)):
                    events.append((rank, core, 'AIV1', family, -1, cycle, cycle, 0, None, {'m_block': 0}))
        if passive_head and lane_idx == 2:
            head = count_base + M0_DISPATCH_HEAD_OFFSET
            prefix, begin, end, peer_slot = (int(raw[head + i]) for i in range(4))
            if prefix or begin or end:
                if not first <= prefix <= begin <= end <= last or peer_slot < 0:
                    raise ValueError(f'rank {rank} core {core}: invalid M0 issue observations')
                events.append((rank, core, 'AIV1', M0_PREFIX_OBS, -1, prefix, prefix, 0, None, {'m_block': 0}))
                issue = dict(m_block=0, src_rank=peer_slot >> 32, src_slot=peer_slot & 0xffffffff)
                events.append((rank, core, 'AIV1', M0_DMA_SUBMIT, -1, begin, end, 0, None, issue))
                if protocol >= 13:
                    # The AIV1 writes these entries in the associated AIC lane's reserved count slots.
                    init = count_base - 2 * DYNAMIC_ITER_PER_CORE + M0_PREFIX_HEAD_OFFSET
                    jetty_begin, jetty_end, offsets_wait, offsets_ready, attempt, expert_flag, own_meta = (
                        int(raw[init + i]) for i in range(7)
                    )
                    if any((jetty_begin, jetty_end, offsets_wait, offsets_ready, attempt, expert_flag, own_meta)):
                        if (not first <= offsets_wait <= offsets_ready <= attempt <= prefix
                                or (jetty_begin or jetty_end) and not first <= jetty_begin <= jetty_end <= offsets_wait
                                or expert_flag and not attempt <= expert_flag <= prefix
                                or own_meta and not offsets_ready <= own_meta <= prefix):
                            raise ValueError(f'rank {rank} core {core}: invalid M0 prefix observations')
                        for family, (start, end) in zip(M0_PREFIX_HEAD_SPANS,
                                                        ((jetty_begin, jetty_end), (offsets_wait, offsets_ready))):
                            if start:
                                events.append((rank, core, 'AIV1', family, -1, start, end, 0, None, {'m_block': 0}))
                        for family, cycle in zip(M0_PREFIX_HEAD_POINTS, (attempt, expert_flag, own_meta)):
                            if cycle:
                                events.append((rank, core, 'AIV1', family, -1, cycle, cycle, 0, None, {'m_block': 0}))
        if passive_head and lane == 1:
            start = count_base + len(DYNAMIC_NAMES)
            simt = [int(raw[start + i]) for i in range(len(M0_SIMT_FIELDS))]
            if any(simt):
                # clock64 payloads are stored in int64 slots. Validate elapsed
                # cycles modulo uint64, then unwrap relative to the first sample.
                first_simt = simt[0]
                recorded = {key: (value - first_simt) % (1 << 64)
                            for key, value in zip(M0_SIMT_FIELDS, simt) if value}
                offsets = list(recorded.values())
                if not first_simt or not simt[-1] or offsets != sorted(offsets) or offsets[-1] >= (1 << 63):
                    raise ValueError(f'rank {rank}: invalid SIMT metadata checkpoints {simt}')
                # The JSON marker uses the enclosing Scalar end. The checkpoint clocks stay in args.
                mark = int(raw[base + FIXED_NAMES.index('AIV_METADATA') * 2 + 1])
                if not first <= mark <= last:
                    raise ValueError(f'rank {rank}: absent enclosing AIV_METADATA event')
                args = {key: first_simt + offset for key, offset in recorded.items()}
                if protocol >= 16:
                    args.update(_metadata_detail(raw, rank, first_simt, mark))
                events.append((rank, core, 'AIV0', M0_METADATA_SIMT, -1, mark, mark, 0, None, args))
    if protocol >= 10:
        _resolve_publications(events)
    return protocol, events


def _metadata_detail(raw, rank, first_simt, metadata_end):
    """Summarize the two e0 Count waves. SIMT and Scalar timestamps stay in their own clocks."""
    base = M0_METADATA_DETAIL_BASE
    values = [int(raw[base + i]) for i in range(M0_PACKET_OFFSET + len(M0_PACKET_FIELDS))]
    result = {}
    if any(values[:M0_PACKET_OFFSET]):
        for wave in range(2):
            at = wave * M0_WAVE_WORDS
            clocks = values[at:at + M0_WAVE_WORDS]
            offsets = [(value - first_simt) % (1 << 64) for value in clocks]
            poll, reduced, scan = offsets[:3]
            reads, stores = offsets[3:35], offsets[35:]
            last_lane = max(range(32), key=reads.__getitem__)
            last_read, last_store = reads[last_lane], max(stores)
            if (not all(clocks) or not poll <= last_read <= last_store <= reduced <= scan < (1 << 63)
                    or any(read > store for read, store in zip(reads, stores))):
                raise ValueError(f'rank {rank}: invalid SIMT Count wave {wave}')
            summary = (poll, last_read, last_store, reduced, scan)
            for key, value in zip(M0_WAVE_FIELDS[:-1], summary):
                result[f'count_w{wave}_{key}'] = first_simt + value
            result[f'count_w{wave}_last_src_rank'] = 32 * wave + last_lane
    packet = values[M0_PACKET_OFFSET:]
    if any(packet):
        if not all(packet) or packet != sorted(packet) or packet[-1] > metadata_end:
            raise ValueError(f'rank {rank}: invalid packed metadata Scalar checkpoints {packet}')
        result.update(zip(M0_PACKET_FIELDS, packet))
    return result


def _resolve_publications(events):
    """Use the native publication boundary for each work family."""
    dispatch, publications = {}, {}
    for _, core, _, family, index, _, end, tile, _, args in events:
        if family == 'AIV_DISPATCH_SYNC':
            # Each core publishes once per routed block in ascending order, including
            # zero-row owners. Early records also carry an explicit block tag.
            dispatch[core, tile if tile is not None else index] = end
        elif family == 'AIV_COMBINE_MTE_PREFIX':
            boundary = ('AIV1_combine_sent_submitted' if args.get('local_progress')
                        else 'AIV1_peer_prefix_stores_submitted')
            publications.setdefault(core, {})[args['block_end']] = (end, boundary)
    limits = {core: sorted(windows) for core, windows in publications.items()}

    for i, event in enumerate(events):
        _, core, _, family, _, start, producer_end, _, _, args = event
        if family not in WORK_FAMILIES:
            continue
        block = args['m_block']
        observed = producer_end
        if family == 'AIV_COMBINE_BLOCK':
            # With in-band sentinels, the row store itself publishes readiness.
            # A core without a recorded local flag also ends at its last row submission.
            boundary = 'AIV1_mte_row_stores_submitted'
            windows = limits.get(core, ())
            index = bisect_right(windows, block)
            if index < len(windows):
                limit = windows[index]
                observed, boundary = publications[core][limit]
                args['block_end'] = limit
        elif family == 'AIV_DISPATCH_BLOCK':
            boundary = 'AIV1_dispatched_submitted'
            observed = dispatch.get((core, block))
        else:
            boundary = 'AIV1_linear1_ready_submitted'
        if observed is None or observed < start:
            raise ValueError(f'core {core}: missing or invalid {boundary} for {family} block {block}')
        args.update(producer_end_cycle=producer_end, completion=boundary)
        events[i] = (*event[:6], observed, *event[7:])


def decode(raw, rank=0):
    """Preserve the nine-field event tuple used by offline analysis."""
    return [event[:9] for event in _decode(raw, rank)[1]]


def _track(lane, family):
    if lane == 'AIC':
        return None if family.endswith('_WAIT') else 0
    if lane == 'AIV0':
        return 1
    return WORK_TRACK.get(_REPLACEMENTS.get(family, family))


def export_trace(raw, directory, rank=0, clock_alignment=None):
    """Write a lossless cycle CSV and compact Chrome/Perfetto JSON for one rank."""
    protocol, events = _decode(raw, rank)
    probe_mode = int(raw[M0_DISPATCH_PROBE_ENABLE]) if protocol >= 12 else None
    offset = clock_alignment['offset_cycles'] if clock_alignment else 0
    origin = clock_alignment['reference_cycle'] if clock_alignment else min(event[5] for event in events)
    tracks = (*TRACKS, 'AIV_1_Combine_CQE') if protocol >= 10 else TRACKS
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'rank{rank:04d}_timer'
    with (directory / f'{stem}.csv').open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        details = ('m_block', 'n_block', 'pass_id', 'rows', 'dispatch_pairs', 'completion')
        if protocol >= 10:
            details += ('producer_end_cycle', 'shared', 'block_end')
        if protocol >= 12:
            details += ('src_rank', 'src_slot', *M0_SIMT_FIELDS)
        if protocol >= 16:
            details += (*M0_WAVE_COLUMNS, *M0_PACKET_FIELDS)
        writer.writerow(('rank', 'core', 'lane', 'family', 'local_index', 'start_cycle', 'end_cycle',
                         'routed_tile', 'dispatch_rows', 'category', *details))
        for event in events:
            writer.writerow((*event[:9], category(event[3]), *(event[9].get(k) for k in details)))

    with (directory / f'{stem}.json').open('w', encoding='utf-8') as out:
        # Stream JSON records: don't keep a second full list of Python event objects.
        out.write('{"traceEvents":[')
        for lane in range(N_CORE_COUNT // len(LANES) * len(tracks)):
            core, lane_idx = divmod(lane, len(tracks))
            label = tracks[lane_idx]
            for name, args in (('thread_name', {'name': f'group_{core:02d}_{label}'}),
                               ('thread_sort_index', {'sort_index': lane})):
                if lane or name != 'thread_name':
                    out.write(',')
                json.dump(dict(ph='M', name=name, pid=rank, tid=lane, args=args), out, separators=(',', ':'))
        visible = 0
        for _, core, lane, family, index, start, end, tile, rows, details in events:
            track = _track(lane, family)
            if probe_mode and probe_mode & 2 and family == 'AIV_DISPATCH_WAIT' and tile == 0:
                track = 2
            if track is None:
                continue
            name = family if index < 0 else f'{family}_{index}'
            tid = core * len(tracks) + track
            duration = (end - start) / CYCLES_PER_US
            event = dict(ph='X', name=name, cat=category(family), pid=rank, tid=tid,
                         ts=(start + offset - origin) / CYCLES_PER_US)
            if family in (*M0_DISPATCH_OBS, M0_PREFIX_OBS, M0_METADATA_SIMT, *M0_PREFIX_HEAD_POINTS):
                event.update(ph='i', s='t')
            elif family in ENVELOPES:
                # 包络与实际工作重叠，用同轨标记保留区间，避免查看器再堆一层泳道。
                event.update(ph='i', s='t', args={'duration_us': duration})
            else:
                event['dur'] = duration
            if details:
                event['args'] = details
            if tile is not None:
                event.setdefault('args', {})['routed_tile'] = tile
                if rows is not None:
                    event['args']['dispatch_rows'] = rows
            out.write(',')
            json.dump(event, out, separators=(',', ':'))
            visible += 1
        out.write('],"metadata":')
        json.dump(dict(timer_protocol=protocol, cycles_per_us=CYCLES_PER_US,
                       raw_event_count=len(events), visible_event_count=visible,
                       origin_cycle=origin, clock_alignment=clock_alignment,
                       kernel_span_us=(max(event[6] for event in events if event[3] == 'KERNEL_TIMING') -
                                       min(event[5] for event in events if event[3] == 'KERNEL_TIMING')) / CYCLES_PER_US,
                       envelopes='Thread markers carry the full interval in args.duration_us',
                       clock='rank0-calibrated' if clock_alignment else 'rank-relative; not synchronized across ranks',
                       dispatch_probe_mode=probe_mode,
                       simt_clock='SIMT clock64 raw cycles. Metadata checkpoints are not on the Scalar timeline.' if protocol >= 12 else None,
                       issue='Scalar command issue, not hardware completion',
                       poll='Scalar polling envelopes can include useful work; gaps are not proof of idle hardware',
                       dispatch_sync='producer AIV1 submitted its block progress after payload stores' if protocol >= 10 else
                                     'payload drain and progress submission; GMM1 issue marks consumer observation',
                       tags=f'Work spans carry full M/N or pass tags. Early issue/wait tags cover {MAX_TAGGED_ITER} records.',
                       index='sequence within this lane and event family, not a global tile ID'),
                  out, separators=(',', ':'))
        out.write('}\n')
    return len(events)


def main():
    parser = argparse.ArgumentParser(description='Decode a little-endian int64 timer buffer without an NPU')
    parser.add_argument('raw', type=Path, help='raw snapshot, e.g. timer.cpu().numpy().tofile(path)')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--rank', default=0, type=int)
    args = parser.parse_args()
    size = args.raw.stat().st_size
    if size not in (V4_BUFFER_SIZE * 8, V8_BUFFER_SIZE * 8, TOTAL_BUFFER_SIZE * 8):
        parser.error(f'expected a v4, v8 or v{TIMER_PROTOCOL_VERSION} timer buffer')
    raw = array('q')
    with args.raw.open('rb') as stream:
        raw.fromfile(stream, size // 8)
    if sys.byteorder != 'little':
        raw.byteswap()
    print(f'{export_trace(raw, args.out_dir, args.rank)} events written to {args.out_dir}')


if __name__ == '__main__':
    main()
