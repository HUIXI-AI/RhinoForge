"""Qwen4 causal KV views, TP8 pages, and the two-head sparse history."""

import math
from types import SimpleNamespace
from weakref import WeakSet

import torch

DEVICE_INDEX_START = 32768
PREFILL_WINDOW = 32 * 128


def _ceil(count, unit):
    return (count + unit - 1) // unit * unit


def _power_capacity(rows):
    return 1 << (rows - 1).bit_length()


def prompt_alignment(start, wide_limit):
    if start >= 8192 and wide_limit > 8192:
        return 4
    return 16


def can_verify(position, rows, compact):
    if position <= 0 or rows not in (2, 4):
        return False
    end = position + rows
    if position >= 8192:
        return bool(compact and end <= min(262144, 1 << position.bit_length()))
    if position >= 2051:
        return end <= 8192
    return bool(compact and end <= 2051)


class KVBuffer:
    def __init__(self, k, v, capacity):
        self.keys, self.values = (
            x.new_empty((capacity, *x.shape[1:])) for x in (k, v)
        )
        self.used = 0


def append_kv(k, v, past, limit):
    begin = 0 if past is None else len(past[0])
    end = begin + len(k)
    if k.shape != v.shape or end == begin or end > limit:
        raise ValueError("invalid KV append")
    bank = past[4] if past is not None else None
    fork = (bank is None or getattr(bank, "sealed", False) or begin < getattr(bank, "protected_length", 0)
            or bank.used != begin or len(bank.keys) < end)
    if fork:
        bank = KVBuffer(k, v, min(limit, max(256, _power_capacity(end))))
    for i, (out, new) in enumerate(((bank.keys, k), (bank.values, v))):
        if begin and fork:
            out[:begin].copy_(past[i])
        out[begin:end].copy_(new)
    bank.used = end
    return bank.keys[:end], bank.values[:end], bank


def _pack_kv(rows, capacity, transpose):
    # Device axes: page, column tile, KV head and replica, token, column lane.
    host = torch.zeros((capacity, 2, 256), dtype=torch.float16)
    if rows is not None:
        host[:len(rows)].copy_(rows)
    tiles = host.reshape(-1, 16, 2, 16, 16).permute(0, 3, 2, 1, 4)
    if transpose:
        tiles = tiles.transpose(3, 4)
    copies = tiles.unsqueeze(3).expand(-1, -1, -1, 4, -1, -1)
    return copies.contiguous().view(1, capacity // 16, 1, 16, 8, 16, 16)


def _unpack_kv(cache, length, transpose):
    pages = _ceil(length, 16) // 16
    pair = cache.cpu()[0, :pages, 0, :, ::4]
    logical = pair.transpose(3, 4) if transpose else pair
    return logical.permute(0, 3, 2, 1, 4).reshape(-1, 2, 256)[:length].float()


class DeviceKV:
    def __init__(self, arena, length):
        self.arena, self.length = arena, length
        self.device_index = False
        self.tail = self.pool = None
        if not hasattr(arena, "views"):
            arena.views = WeakSet()
        arena.views.add(self)

    def reusable(self):
        if getattr(self.arena, "sealed", False) or self.length < getattr(self.arena, "protected_length", 0):
            return False
        if self.length == self.arena.used:
            return True
        return not any(view.length > self.length for view in self.arena.views)

    def host(self):
        data = (_unpack_kv(x, self.length, transpose) for x, transpose in
                ((self.arena.keys, False), (self.arena.values, True)))
        return (*data, *self.index_history(), None)

    def index_history(self):
        if self.device_index:
            complete, suffix = divmod(self.length, 4)
            begin = complete * 4 - self.arena.raw_start
            return (self.arena.raw[begin:begin + suffix].cpu().float(),
                    self.arena.pool[:complete].cpu().float())
        return self.tail, self.pool

    @staticmethod
    def _page_storage(rows, pages, device, graph):
        shape = (1, pages, 1, 16, 8, 16, 16)
        k, v = (torch.empty(shape, dtype=torch.float16, device=device) for _ in range(2))
        if rows < pages * 16:
            if k.device.type == "rpu" and graph is not None:
                graph.clear_pages(k, v, rows)
            else:
                suffix = [x[:, rows // 16:].view(1, 1, -1) for x in (k, v)]
                if k.device.type == "rpu":
                    torch.ops.rpu.zero_contiguous_tensor_blocks_sized(suffix, 0)
                else:
                    for tail in suffix:
                        tail.zero_()
        return SimpleNamespace(keys=k, values=v, used=0)

    @classmethod
    def _start_window(cls, rows, limit, device="rpu", *, graph=None):
        if rows % 128 or not 128 <= rows <= min(4096, limit) or limit > 262144:
            raise ValueError("invalid initial KV window")
        count = min(512, _ceil(limit, 16) // 16)
        return cls(cls._page_storage(rows, count, device, graph), 0)

    @classmethod
    def _import_pages(cls, past, position, capacity, device, graph):
        pair = (None, None) if past is None else past[:2]
        if any((0 if x is None else len(x)) != position for x in pair):
            raise ValueError("CPU KV prefix length changed")
        if not position:
            shape = (1, capacity // 16, 1, 16, 8, 16, 16)
            keys, values = (torch.zeros(shape, dtype=torch.float16, device=device) for _ in range(2))
        elif graph is None or _ceil(position, 128) > min(8192, capacity):
            keys, values = (_pack_kv(x, capacity, transposed).to(device)
                            for x, transposed in zip(pair, (False, True)))
        else:
            if any(x.shape != (position, 2, 256) for x in pair):
                raise ValueError("invalid draft KV layout")
            copied = _ceil(position, 128)
            staged = []
            for x in pair:
                tile = torch.empty((copied, 2, 256), dtype=torch.float16)
                tile[:position].copy_(x)
                tile[position:].zero_()
                staged.append(tile.to(device))
            arena = cls._page_storage(copied, capacity // 16, device, graph)
            graph.expand_pages(*staged, arena.keys, arena.values)
            return arena
        return SimpleNamespace(keys=keys, values=values)

    @classmethod
    def reserve(cls, past, position, device="rpu", *, rows=1, limit=2051,
                preallocate=False, graph=None):
        end = position + rows
        if (position < 0 or rows not in (1, 2, 4, 64, 128) or
                end > min(limit, 32768) or limit > 262144):
            raise ValueError("invalid attention position")
        if isinstance(past, DeviceKV) and past.arena.keys.ndim != 7:
            raise ValueError("expected paged KV history")
        if isinstance(past, cls):
            if past.length != position:
                raise ValueError("device KV prefix length changed")
            arena = past.arena
            if 16 * arena.keys.size(1) >= end:
                if not past.reusable():
                    arena = SimpleNamespace(keys=arena.keys.clone(), values=arena.values.clone())
                arena.used = end
                return cls(arena, end)
            past = past.host()
        minimum = 8192 if rows == 128 or preallocate else 256
        capacity = min(_ceil(limit, 16), max(minimum, _power_capacity(end)))
        arena = cls._import_pages(past, position, capacity, device, graph)
        arena.used = end
        return cls(arena, end)

    def _attach_index(self, past, position, raw_limit, pool_capacity, device, message):
        # The raw suffix retains position modulo four. The pool contains exactly
        # the completed groups, including those belonging to older live views.
        self.device_index = True
        arena = self.arena
        if isinstance(past, type(self)) and past.device_index and past.arena is arena:
            return self
        tail, pool = past.index_history() if isinstance(past, DeviceKV) else past[2:4]
        groups, suffix = divmod(position, 4)
        if (tail is None or pool is None or tail.shape != (suffix, 128) or
                pool.shape != (groups, 128)):
            raise ValueError(message)
        start = 4 * groups
        if hasattr(arena, "raw") and arena.raw_start <= start:
            if suffix:
                i = start - arena.raw_start
                arena.raw[i:i + suffix].copy_(tail.half())
            arena.pool[:groups].copy_(pool.half())
            return self
        raw = torch.zeros((raw_limit - start, 128), dtype=torch.float16)
        pooled = torch.zeros((pool_capacity, 128), dtype=torch.float16)
        raw[:suffix].copy_(tail)
        pooled[:groups].copy_(pool)
        arena.raw_start = start
        arena.raw, arena.pool = raw.to(device), pooled.to(device)
        return self

    @classmethod
    def reserve_index(cls, past, position, limit, device="rpu", *, rows=1,
                      preallocate=False, graph=None):
        if past is None or rows not in (1, 2, 4) or not 1 <= position <= 8192 - rows:
            raise ValueError("invalid QSA device-selection prefix")
        view = cls.reserve(past, position, device, rows=rows, limit=limit,
                           preallocate=preallocate, graph=graph)
        capacity = min(8192, view.arena.keys.size(1) * 16)
        return view._attach_index(past, position, capacity, 2048, device, "invalid QSA block history")


class CompactKV(DeviceKV):
    def host(self):
        return (self.arena.keys[:self.length].cpu().float(),
                self.arena.values[:self.length].cpu().float(), *self.index_history(), None)

    @classmethod
    def reserve(cls, past, position, device="rpu", *, rows=1, limit=262144, graph=None):
        end = position + rows
        if position < 2048 or rows not in (1, 2, 4, 64, 128) or not end <= limit <= 262144:
            raise ValueError("invalid compact KV position")
        if past is None:
            raise ValueError("missing compact KV prefix")
        if isinstance(past, DeviceKV) and past.length != position:
            raise ValueError("device KV prefix length changed")

        compact = isinstance(past, cls)
        if compact and len(past.arena.keys) >= end and past.reusable():
            past.arena.used = end
            return cls(past.arena, end)
        from_pages = (graph is not None and position == 8192 and isinstance(past, DeviceKV) and
                      past.arena.keys.ndim == 7 and past.arena.keys.size(1) == 512)
        copy_on_device = compact and graph is not None and position >= 8192
        if not from_pages:
            if compact:
                source = (past.arena.keys[:position], past.arena.values[:position])
            elif isinstance(past, DeviceKV):
                source = past.host()[:2]
            else:
                source = past[:2]
            if len(source) != 2 or any(x.shape != (position, 2, 256) for x in source):
                raise ValueError("invalid compact KV prefix")
        capacity = min(_ceil(limit, 4), _power_capacity(end) + 1024)
        keys, values = (torch.empty((capacity, 2, 256), dtype=torch.float16, device=device)
                        for _ in range(2))
        if from_pages:
            graph.compact_pages(past.arena.keys, past.arena.values, keys, values)
        elif copy_on_device:
            graph.compact_copy(past.arena.keys, past.arena.values, keys, values, position)
        else:
            for dest, src in zip((keys, values), source):
                dest[:position].copy_(src.half())
        return cls(SimpleNamespace(keys=keys, values=values, used=end), end)

    @classmethod
    def reserve_index(cls, past, position, limit, device="rpu", *, rows=1, graph=None):
        if position < 8192 or rows not in (1, 2, 4, 64, 128) or (rows >= 64 and position % 4):
            raise ValueError("invalid long device selection range")
        view = cls.reserve(past, position, device, rows=rows, limit=limit, graph=graph)
        capacity = len(view.arena.keys)
        pool_rows = max(4096, _power_capacity(_ceil(capacity, 4) // 4))
        return view._attach_index(past, position, capacity, pool_rows, device, "invalid long QSA block history")


def private_suffix(banks, position, total, append, cleanup):
    """Borrow only unused capacity under the generation lock, with a separate cursor.

    The prompt is an immutable multiple of four. No raw index group is shared.
    A partial last tile may write up to the next 64-row boundary. Reserve
    its physical extent even when the decode budget ends before the padding.
    """
    end = max(_ceil(total, 64), total + append)
    if (not banks or position < DEVICE_INDEX_START or position % 128 or total < position
            or append < 0 or end <= position or end > 262144):
        return None
    for bank in banks:
        if not isinstance(bank, CompactKV) or not bank.device_index:
            return None
        a = bank.arena
        if (not getattr(a, "sealed", False)
                or a.used != position or bank.length != position or len(a.views) != 1
                or getattr(a, "borrowed", False)
                or len(a.keys) < end or len(a.values) != len(a.keys)
                or a.raw_start > position or a.raw_start % 4 or a.raw_start + len(a.raw) != len(a.keys)
                or 4 * len(a.pool) < len(a.keys)):
            return None
    # All banks must qualify before any metadata or storage can change.
    views = []
    for bank in banks:
        a = bank.arena
        arena = SimpleNamespace(keys=a.keys, values=a.values, raw=a.raw, raw_start=a.raw_start,
                                pool=a.pool, used=position)
        child = CompactKV(arena, position)
        child.device_index = True
        views.append(child)
    cleanup.callback(_clear_private_suffix, banks, position, end)
    for bank in banks:
        bank.arena.borrowed = True
    return views


def _clear_private_suffix(banks, position, end):
    # Clear the entire reserved span, including any incomplete final group.
    # Unused pooled rows must remain zero for the next narrow index scan.
    tensors = []
    for bank in banks:
        a = bank.arena
        tensors.extend((a.keys[position:end], a.values[position:end],
                        a.raw[position-a.raw_start:end-a.raw_start], a.pool[position//4:(end+3)//4]))
    if tensors[0].device.type == "rpu":
        torch.ops.rpu.zero_contiguous_tensor_blocks_sized([x.view(1, 1, -1) for x in tensors], 0)
    else:
        for tensor in tensors:
            tensor.zero_()
    for bank in banks:
        bank.arena.borrowed = False


def index_scores(q, keys):
    dots = torch.matmul(q, keys.transpose(0, 1))
    return dots.relu_().sum(dim=1) / math.sqrt(128)


def decode_positions(q, keys, length):
    if len(q) != 1 or len(keys) != length // 4 or length <= 2051:
        raise ValueError("expected one sparse query and its complete key pool")
    block_ids = torch.topk(index_scores(q, keys), 512, dim=1).indices[0]
    first_tokens = 4 * block_ids.sort().values[:, None]
    full = (first_tokens + torch.arange(4)).reshape(-1)
    tail_start = length - length % 4
    return torch.cat((full, torch.arange(tail_start, length))) if tail_start < length else full
