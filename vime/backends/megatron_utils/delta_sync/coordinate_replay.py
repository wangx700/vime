"""Record element-preserving tensor operations during native HF slot discovery."""

from dataclasses import dataclass
from math import prod

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.weak import WeakIdKeyDictionary


@dataclass(frozen=True)
class Slice:
    inner: int
    source_size: int
    size: int
    start: int
    step: int

    def apply(self, indices, values):
        axis = (indices // self.inner) % self.source_size
        offset = axis - self.start
        inside = (offset >= 0) & (offset < self.size * self.step)
        if self.step != 1:
            inside &= offset.remainder(self.step) == 0
        take = inside.nonzero(as_tuple=True)[0]
        indices = indices.index_select(0, take)
        outer = indices // (self.inner * self.source_size)
        dest = (outer * self.size + offset[take] // self.step) * self.inner + indices.remainder(self.inner)
        return dest, values.index_select(0, take)


@dataclass(frozen=True)
class Concatenate:
    # A single contiguous block only needs its offset.
    block_size: int | None
    gap: int
    offset: int

    def apply(self, indices, values):
        if self.block_size is not None:
            indices = indices + (indices // self.block_size) * self.gap
        if self.offset:
            indices = indices + self.offset
        return indices, values


@dataclass(frozen=True)
class Permute:
    # Each output axis selects one input axis using its logical row-major stride.
    axes: tuple

    def apply(self, indices, values):
        dest = torch.zeros_like(indices)
        for stride, size in self.axes:
            dest = dest * size + (indices // stride).remainder(size)
        return dest, values


@dataclass(frozen=True)
class CoordinateReplay:
    # Output slot -> paths from this local shard -> operations along each path.
    slots: tuple

    def convert(self, indices, values):
        present = (~values.isnan()).nonzero(as_tuple=True)[0]
        source = indices.index_select(0, present).long()
        values = values.index_select(0, present)
        counts, positions, payloads = [], [], []
        for paths in self.slots:
            pieces, weights = [], []
            for path in paths:
                idx, val = source, values
                for op in path:
                    if not idx.numel():
                        break
                    idx, val = op.apply(idx, val)
                pieces.append(idx)
                weights.append(val)
            if len(paths) == 1:
                idx, val = pieces[0], weights[0]
            elif paths:
                idx, val = torch.cat(pieces), torch.cat(weights)
            else:
                idx, val = source[:0], values[:0]
            # Match the full converter's flat scan even for fan-out or transposition.
            if len(paths) > 1 or any(isinstance(op, Permute) for path in paths for op in path):
                idx, order = idx.sort()
                val = val.index_select(0, order)
            counts.append(idx.numel())
            positions.append(idx.to(torch.int32))
            payloads.append(val)
        counts = torch.tensor(counts, dtype=torch.int64, device="cpu")
        if len(positions) == 1:
            return counts, positions[0], payloads[0]
        return counts, torch.cat(positions), torch.cat(payloads)


class CoordinateRecorder(TorchDispatchMode):
    """Observe the real merge and converter once. Retain geometry, never probe tensors."""

    _flat_identity = {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.clone.default",
        "aten.alias.default",
        "aten.detach.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.unsqueeze.default",
        "aten.contiguous.default",
    }

    def __init__(self):
        super().__init__()
        self.paths = WeakIdKeyDictionary()

    def begin(self, source, owner):
        self.paths[source] = ((owner,),)
        self.supported = True

    def finish(self, outputs):
        if not self.supported or any(tensor not in self.paths for tensor in outputs):
            return None
        slots = [self.paths[t] for t in outputs]
        owners = {path[0] for paths in slots for path in paths}
        return {
            owner: CoordinateReplay(tuple(tuple(path[1:] for path in paths if path[0] == owner) for paths in slots))
            for owner in owners
        }

    def _append(self, source, op):
        return tuple(path + (op,) for path in self.paths[source])

    def _slice(self, source, dim, start, size, step=1):
        dim %= source.ndim
        if start == 0 and step == 1 and size == source.shape[dim]:
            return self.paths[source]
        op = Slice(prod(source.shape[dim + 1 :]), source.shape[dim], size, start, step)
        return self._append(source, op)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if not self.supported:
            if func._schema.is_mutable:
                self.paths.clear()
            return out
        op = str(func)
        src = args[0] if args else None
        if op == "aten.full_like.default" and args[1] != args[1]:
            # Missing TP shards are filled with NaNs and contribute no coordinates.
            self.paths[out] = ()
        elif op in {"aten.cat.default", "aten.stack.default"}:
            dim = (args[1] if len(args) > 1 else 0) % out.ndim
            inner = prod(out.shape[dim + 1 :])
            repeated = prod(out.shape[:dim]) > 1
            paths, offset = [], 0
            for tensor in src:
                if tensor not in self.paths:
                    self.supported = False
                    break
                span = inner if op == "aten.stack.default" else tensor.shape[dim] * inner
                gap = out.shape[dim] * inner - span
                block = span if repeated and gap else None
                if offset or block:
                    paths.extend(self._append(tensor, Concatenate(block, gap, offset)))
                else:
                    paths.extend(self.paths[tensor])
                offset += span
            self.paths[out] = tuple(paths)
        elif not isinstance(src, torch.Tensor) or src not in self.paths:
            self.supported = False
        elif op in self._flat_identity:
            self.paths[out] = self.paths[src]
        elif op == "aten.slice.Tensor":
            dim = args[1] if len(args) > 1 else 0
            bounds = (*args[2:], None, None, None)
            start, _, step = slice(*bounds[:3]).indices(src.shape[dim])
            self.paths[out] = self._slice(src, dim, start, out.shape[dim], step)
        elif op == "aten.select.int":
            _, dim, index = args
            self.paths[out] = self._slice(src, dim, index % src.shape[dim], 1)
        elif op in {"aten.split.Tensor", "aten.split_with_sizes.default", "aten.unbind.int"}:
            dim = (args[1] if len(args) > 1 else 0) if op == "aten.unbind.int" else (args[2] if len(args) > 2 else 0)
            start = 0
            for tensor in out:
                size = 1 if op == "aten.unbind.int" else tensor.shape[dim]
                self.paths[tensor] = self._slice(src, dim, start, size)
                start += size
        elif op in {"aten.permute.default", "aten.transpose.int", "aten.t.default"}:
            axes = list(range(src.ndim))
            if op == "aten.permute.default":
                axes = [axis % src.ndim for axis in args[1]]
            elif op == "aten.transpose.int":
                a, b = args[1:]
                axes[a], axes[b] = axes[b], axes[a]
            else:
                axes.reverse()
            self.paths[out] = self._append(src, Permute(tuple((prod(src.shape[a + 1 :]), src.shape[a]) for a in axes)))
        else:
            # Arithmetic, mutation and data-dependent indexing require native conversion.
            self.supported = False
        if not self.supported and func._schema.is_mutable:
            self.paths.clear()
        return out
