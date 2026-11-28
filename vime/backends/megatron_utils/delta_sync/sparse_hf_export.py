"""Sparse-coordinate probes backed by VIME's existing full HF converter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True)
class ShardCoordinates:
    """Map sorted local offsets using contiguous TP blocks or the FC1 gate/up split."""

    offset: int
    block_elements: int = 0
    block_gap: int = 0
    gate_elements: int = 0
    output_limit: int | None = None

    @classmethod
    def columns(cls, width, size, rank, output_limit=None):
        return cls(offset=rank * width, block_elements=width, block_gap=(size - 1) * width, output_limit=output_limit)

    def convert(self, indices, values):
        # The reference probe reserves NaNs for absent coordinates. Preserve that
        # convention, including for NaNs present in the changed values themselves.
        if self.block_gap:
            block = indices // self.block_elements
            indices = indices + block * self.block_gap
        if self.offset and not self.gate_elements:
            indices = indices + self.offset
        keep = ~values.isnan()
        if self.output_limit is not None:
            keep &= indices < self.output_limit
        keep = keep.nonzero(as_tuple=True)[0]
        indices = indices.index_select(0, keep)
        values = values.index_select(0, keep)
        if self.gate_elements:
            # compact_shard_masks emits ascending offsets: gate precedes up.
            gate_count = torch.searchsorted(indices, self.gate_elements).item()
            counts = [gate_count, indices.numel() - gate_count]
            indices = indices.remainder(self.gate_elements) + self.offset
        else:
            counts = [indices.numel()]
        return torch.tensor(counts, dtype=torch.int64, device="cpu"), indices.to(torch.int32), values


@dataclass
class SparseHFProbe:
    """Reconstruct only a local placeholder, never a distributed full weight.

    Missing TP shards contain NaN. The ordinary merge and model converter
    therefore carry real changed values to their exact checkpoint positions.
    This deliberately retains bounded dense probe buffers, not O(delta) memory.
    """

    args: object
    model_name: str
    info: object
    tp_rank: int
    tp_size: int

    def _shard_topology(self):
        attrs = self.info.attrs
        if attrs.get("tensor_model_parallel", False) and attrs.get("parallel_mode") != "duplicated":
            return self.tp_size, self.tp_rank
        return 1, 0

    def expert_coordinates(self, shape, slots):
        model = self.model_name.lower().replace("_", "").replace("-", "")
        if model not in {"qwen3moe", "qwen3moeconfig", "qwen3moeforcausallm"} or len(shape) != 2:
            return None
        match = re.fullmatch(
            r"module\.module\.decoder\.layers\.(\d+)\.mlp\.experts\.linear_fc([12])\.weight(\d+)", self.info.name
        )
        if match is None:
            return None
        layer, projection, expert = match.groups()
        attrs = self.info.attrs
        if attrs.get("partition_sections") is not None or not all(shape):
            return None
        size, rank = self._shard_topology()
        if size > 1 and attrs.get("partition_stride", 1) not in ((1, 2) if projection == "1" else (1,)):
            return None
        rows, columns = shape
        prefix = f"model.layers.{layer}.mlp.experts.{expert}."
        if projection == "1":
            if rows % 2 or (size > 1 and attrs.get("partition_dim") != 0):
                return None
            output_shape = (rows // 2 * size, columns)
            expected = [(prefix + name, output_shape) for name in ("gate_proj.weight", "up_proj.weight")]
            gate_elements = rows // 2 * columns
        else:
            # Grouped FC2 can report partition_dim=0; _merge_param_partitions
            # concatenates its columns for both zero and one.
            if size > 1 and attrs.get("partition_dim") not in (0, 1):
                return None
            expected = [(prefix + "down_proj.weight", (rows, columns * size))]
            gate_elements = 0
        if slots != expected:
            return None
        if gate_elements:
            return ShardCoordinates(offset=rank * gate_elements, gate_elements=gate_elements)
        return ShardCoordinates.columns(columns, size, rank)

    @torch.inference_mode(False)
    def discover_slots(self, param):
        """Classify the actual converter output while discovering the local slot table."""
        merged = self._merge_shards(
            torch.full(tuple(param.shape), float("nan"), dtype=param.dtype, device=param.device)
        )
        version = merged._version
        outputs = self._convert_to_hf(merged)
        slots = [(name, tuple(value.shape)) for name, value in outputs.items()]
        layout = self.expert_coordinates(param.shape, slots)
        if layout is None and len(outputs) == 1 and merged._version == version:
            layout = self._plain_coordinates(param.shape, merged, next(iter(outputs.values())))
        return slots, layout

    def _plain_coordinates(self, shape, merged, output):
        # A single contiguous alias at offset zero preserves flat order. A shorter
        # prefix also covers the HF converter slicing off padded vocabulary rows.
        if (
            len(shape) not in (1, 2)
            or output.ndim != len(shape)
            or not output.numel()
            or output.shape[1:] != merged.shape[1:]
            or output.shape[0] > merged.shape[0]
            or not merged.is_contiguous()
            or not output.is_contiguous()
            or output.is_neg()
            or merged.device.type == "meta"
            or output.device != merged.device
            or output.storage_offset() != merged.storage_offset()
            or output.data_ptr() != merged.data_ptr()
        ):
            return None
        size, rank = self._shard_topology()
        # The native TP merge reorders these sections before convert_to_hf sees them.
        if size > 1 and (self.info.attrs.get("partition_sections") is not None or "linear_fc1." in self.info.name):
            return None
        limit = output.numel() if output.numel() < merged.numel() else None
        if merged.shape == (shape[0] * size, *shape[1:]):
            return ShardCoordinates(offset=rank * prod(shape), output_limit=limit)
        if len(shape) == 2 and merged.shape == (shape[0], shape[1] * size):
            return ShardCoordinates.columns(shape[1], size, rank, limit)
        return None

    def _merge_shards(self, tensor):
        from ..update_weight.common import _merge_param_partitions

        attrs = self.info.attrs
        size, rank = self._shard_topology()
        if size > 1:
            stride = attrs.get("partition_stride", 1)
            if stride != 1 and not (stride == 2 and "linear_fc1" in self.info.name):
                raise ValueError(f"Unsupported sparse partition stride {stride}: {self.info.name}")
            missing = torch.full_like(tensor, float("nan"))
            partitions = [missing] * size
            partitions[rank] = tensor
            tensor = _merge_param_partitions(
                self.info.name,
                partitions,
                attrs["partition_dim"],
                attrs.get("partition_sections"),
            )
        return tensor

    def _convert_to_hf(self, tensor):
        from ..megatron_to_hf import convert_to_hf

        converted = convert_to_hf(self.args, self.model_name, self.info.name, tensor, quantization_config=None)
        result = {}
        for name, value in converted:
            if name in result or value.dtype != tensor.dtype:
                raise ValueError(f"Unsupported sparse conversion output: {name} (duplicate name or dtype change)")
            result[name] = value
        return result

    def megatron_to_hf(self, tensor):
        return self._convert_to_hf(self._merge_shards(tensor))


class SparseHFExporter:
    """Share native VIME conversion between full seeds and sparse probes."""

    def __init__(self, args, model, *, model_name, quantization_config):
        if quantization_config is not None:
            raise ValueError("VIME sparse coordinate conversion requires unquantized floating weights")
        if getattr(args, "dspark_enabled", False) or getattr(args, "enable_mtp_training", False):
            raise ValueError("VIME sparse coordinate conversion does not support draft/MTP weights")
        self.args = args
        self.model = model
        self.model_name = model_name
        self.direct = None

    def record_directory(self):
        from ..update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        self.direct = HfWeightIteratorDirect(self.args, self.model, self.model_name, quantization_config=None)
        infos = (info for bucket in self.direct.megatron_local_param_info_buckets for info in bucket)
        return sorted(infos, key=lambda info: info.name)

    def local_weights(self):
        from ..update_weight.common import named_params_and_buffers

        return dict(named_params_and_buffers(self.args, self.model))

    def get_hf_weight_chunks(self):
        # Export the live model, never a possibly stale training CPU backup.
        if self.direct is None:
            self.record_directory()
        yield from self.direct.get_hf_weight_chunks(self.local_weights())
