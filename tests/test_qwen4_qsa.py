"""Host oracles for causal Top-512 selection and the 8192-token KV transition."""

from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import CompactKV, DeviceKV, decode_positions
from rpu_backend.adapters.qwen4_moe.text_model import sparse_mask
from rpu_backend.adapters.qwen4_moe.tp_layer_graph import additive_mask, commit_tail


def _queries(pos, length):
    # Alternating queries rank either the oldest or newest complete groups
    # highest. All scores are positive and distinct, including future groups.
    q = torch.zeros(len(pos), 4, 128)
    q[torch.arange(len(pos)), 0, pos % 2] = 1
    keys = torch.zeros(length // 4, 128)
    keys[:, 0] = torch.arange(len(keys), 0, -1)
    keys[:, 1] = torch.arange(1, len(keys) + 1)
    return q, keys


def _expected(pos, length):
    end = (pos[:, None] + 1) // 4
    first = (pos[:, None] % 2) * (end - 512)
    groups = first + torch.arange(512)
    tokens = torch.arange(length)[None]
    selected = (tokens >= first * 4) & (tokens < (first + 512) * 4)
    tail = (tokens >= end * 4) & (tokens <= pos[:, None])
    return groups, selected | tail


@pytest.mark.parametrize("start", [2048, 8064, 8192])
def test_causal_qsa_prompt_formats(start):
    length = start + 128
    pos = torch.arange(start, length)
    q, keys = _queries(pos, length)
    groups, visible = _expected(pos, length)
    assert torch.equal(sparse_mask(q, keys, pos, length), visible)
    compact = sparse_mask(q, keys, pos, length, compact=True)
    assert compact.dtype == torch.int32 and torch.equal(compact, groups)
    packed = sparse_mask(q, keys, pos, length, additive=True)
    if length <= 8192:
        assert packed.dtype == torch.int16 and torch.equal(packed.sort(dim=1).values, groups)
    else:
        assert packed.dtype == torch.float16
        assert torch.equal(packed == 0, visible)
        assert torch.equal(packed.isneginf(), ~visible)


@pytest.mark.parametrize("length", [2052, 2053, 8190, 8191, 8192, 8193, 8194, 8195, 8196])
def test_qsa_single_row_keeps_only_live_tail_and_masks_page_padding(length):
    pos = torch.tensor([length - 1])
    q, keys = _queries(pos, length)
    _, visible = _expected(pos, length)
    selected = decode_positions(q, keys, length)
    assert len(selected) == 2048 + length % 4
    assert torch.equal(selected, visible[0].nonzero().flatten())
    additive = additive_mask(pos, length, selected, None)
    assert torch.equal(additive[:, :length] == 0, visible)
    assert additive[:, length:].isneginf().all()


@pytest.mark.parametrize("length", [32768, 65536, 131072, 131076, 262143, 262144])
def test_compact_qsa_keeps_full_width_group_ids_at_long_context(length):
    # The last group at 256K is 65535. A signed 16-bit index would wrap.
    pos = torch.arange(length - 4, length)
    q, keys = _queries(pos, length)
    groups, visible = _expected(pos, length)
    packed = sparse_mask(q, keys, pos, length, compact=True)
    assert packed.dtype == torch.int32 and torch.equal(packed, groups)
    for i, p in enumerate(pos.tolist()):
        selected = decode_positions(q[i:i + 1], keys[:(p + 1) // 4], p + 1)
        assert torch.equal(selected, visible[i].nonzero().flatten())


@pytest.mark.parametrize("valid", [61, 62, 63, 64])
def test_qsa_padded_prompt_commits_only_live_index_history(valid):
    start = 8128
    end = start + valid
    raw = torch.arange(64).view(-1, 1).expand(-1, 640).float()
    raw[valid:].fill_(float('nan'))
    pool = torch.arange(2048).view(-1, 1).expand(-1, 128).float()
    kv = DeviceKV(SimpleNamespace(used=8192), 8192)
    kv.pool = pool
    commit_tail(kv, raw, start, valid)
    tail, history = kv.index_history()
    assert kv.arena.used == kv.length == end
    assert torch.equal(tail, raw[valid - end % 4:valid, -128:])
    assert torch.equal(history, pool[:end // 4])


def test_qsa_paged_to_compact_preserves_both_heads_and_completed_groups():
    position = 8192
    gen = torch.Generator().manual_seed(17)
    k, v = (torch.randn(position, 2, 256, generator=gen, dtype=torch.float16) for _ in range(2))
    pool = torch.randn(position // 4, 128, generator=gen, dtype=torch.float16)
    past = (k[:-1], v[:-1], torch.zeros(3, 128), pool[:-1])
    page = DeviceKV.reserve_index(past, position - 1, 16384, "cpu")
    # Finish the final paged row, including its index key, on the host.
    page.arena.keys[0, -1, 0, :, :, -1, :] = k[-1].reshape(2, 16, 16).transpose(0, 1).repeat_interleave(4, 1)
    page.arena.values[0, -1, 0, :, :, :, -1] = v[-1].reshape(2, 16, 16).transpose(0, 1).repeat_interleave(4, 1)
    page.arena.pool[-1] = pool[-1]
    compact = CompactKV.reserve_index(page, position, 16384, "cpu")
    assert compact.length == position + 1 and compact.arena.raw_start == position
    assert torch.equal(compact.arena.keys[:position], k)
    assert torch.equal(compact.arena.values[:position], v)
    compact.arena.raw[0].fill_(17)
    tail, history = compact.index_history()
    assert torch.equal(history, pool) and torch.equal(tail, torch.full((1, 128), 17.0))
    assert page.index_history()[0].numel() == 0


def test_sealed_device_prefix_forks_only_visible_history():
    n, capacity = 36864, 36864 + 256
    shape = (capacity, 2, 256)
    arena = SimpleNamespace(keys=torch.full(shape, 3, dtype=torch.float16),
                            values=torch.full(shape, 4, dtype=torch.float16),
                            raw=torch.full((256, 128), -5, dtype=torch.float16),
                            pool=torch.full((capacity // 4, 128), 6, dtype=torch.float16),
                            used=n, raw_start=n, sealed=True)
    source = CompactKV(arena, n)
    source.device_index = True
    arena.pool[n // 4:].fill_(-7)
    copies = []

    def copy(keys, values, output_k, output_v, length):
        copies.append(length)
        output_k[:length].copy_(keys[:length])
        output_v[:length].copy_(values[:length])

    for rows in (128, 1):
        branch = CompactKV.reserve_index(source, n, capacity, device="cpu", rows=rows,
                                         graph=SimpleNamespace(compact_copy=copy))
        child = branch.arena
        assert child is not arena and child.used == n + rows and child.raw_start == n
        assert arena.used == n and child.pool[0, 0] == child.pool[n // 4 - 1, -1] == 6
        assert not child.pool[n // 4:].count_nonzero() and not child.raw.count_nonzero()
        assert child.keys[n - 1, 1, -1] == 3 and child.values[0, 0, 0] == 4
        for name in ("keys", "values", "pool", "raw"):
            assert getattr(child, name).data_ptr() != getattr(arena, name).data_ptr()
            getattr(child, name)[0].zero_()
        assert arena.keys[0, 0, 0] == 3 and arena.values[0, 0, 0] == 4
        assert arena.pool[0, 0] == 6 and arena.raw[0, 0] == -5
        del child, branch
    assert copies == [n, n]


def test_private_suffix_capacity_alias_gates_and_cleanup():
    from contextlib import ExitStack
    from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import private_suffix

    start = 36864
    end = start + 256 + 7
    capacity = end + 1

    def bank():
        a = SimpleNamespace(used=start, sealed=True, raw_start=start-8,
                            keys=torch.ones(capacity, 1), values=torch.ones(capacity, 1),
                            raw=torch.ones(capacity-start+8, 1), pool=torch.ones(capacity//4 + 1, 1))
        v = CompactKV(a, start)
        v.device_index = True
        return v

    banks = [bank(), bank()]
    with ExitStack() as cleanup:
        def lease(append=7, total=start+256):
            return private_suffix(banks, start, total, append, cleanup)

        assert lease(9) is None and lease(total=start+257) is None and lease(0, start) is None
        owner = banks[1].arena
        other = CompactKV(owner, start)
        assert lease() is None
        del other
        owner.sealed = False
        assert lease() is None
        owner.sealed = True
        owner.used += 1
        assert lease() is None
        owner.used -= 1
        assert not any(getattr(x.arena, "borrowed", False) for x in banks)
        children = lease()
        assert len(children) == 2 and lease() is None
        for source, branch in zip(banks, children, strict=True):
            assert source.arena is not branch.arena and source.arena.borrowed and not source.reusable()
            assert branch.reusable() and branch.device_index
            for name in ("keys", "values", "pool", "raw"):
                assert getattr(branch.arena, name) is getattr(source.arena, name)
            live = CompactKV.reserve_index(branch, start, capacity, device="cpu", rows=128)
            assert live.arena is branch.arena and branch.arena.used == start+128
            assert source.arena.used == start
    for view in banks:
        a = view.arena
        assert not a.borrowed and a.sealed
        for x, lo, hi in ((a.keys, start, end), (a.values, start, end),
                          (a.raw, 8, 8+end-start), (a.pool, start//4, (end+3)//4)):
            assert x[lo-1] == x[hi] == 1 and not x[lo:hi].count_nonzero()

def test_borrowed_suffix_covers_the_physical_prompt_padding():
    from contextlib import ExitStack
    from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import private_suffix

    start = 36864
    for rows, append, extent in ((1, 0, 64), (63, 0, 64), (64, 0, 64),
                                 (65, 1, 128), (66, 100, 166), (127, 0, 128)):
        for available in (extent - 1, extent + 4):
            size = start + available
            a = SimpleNamespace(used=start, sealed=True, raw_start=start-4,
                                keys=torch.ones(size, 1), values=torch.ones(size, 1),
                                raw=torch.ones(available+4, 1), pool=torch.ones((size+3)//4, 1))
            bank = CompactKV(a, start)
            bank.device_index = True
            with ExitStack() as cleanup:
                child = private_suffix([bank], start, start+rows, append, cleanup)
                assert (child is not None) == (available >= extent)
            for storage, lo, hi in ((a.keys, start, start+extent), (a.values, start, start+extent),
                                    (a.raw, 4, 4+extent), (a.pool, start//4, (start+extent+3)//4)):
                if child is None:
                    assert storage.all()
                else:
                    assert storage[lo-1] and storage[hi] and not storage[lo:hi].count_nonzero()
