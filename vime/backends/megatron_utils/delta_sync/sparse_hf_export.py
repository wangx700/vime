"""Sparse-coordinate probes backed by VIME's existing full HF converter."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ExpertCoordinates:
    """Map sorted local FC1/FC2 changes to the checkpoint slots discovered at seed."""

    tp_size: int
    tp_rank: int
    columns: int
    gate_elements: int

    def convert(self, indices, values):
        # The reference probe reserves NaNs for absent coordinates. Preserve that
        # convention, including for NaNs present in the changed values themselves.
        keep = (~values.isnan()).nonzero(as_tuple=True)[0]
        indices = indices.index_select(0, keep)
        values = values.index_select(0, keep)
        if self.gate_elements:
            # compact_shard_masks emits ascending offsets: gate precedes up.
            gate_count = torch.searchsorted(indices, self.gate_elements).item()
            counts = [gate_count, indices.numel() - gate_count]
            indices = indices.remainder(self.gate_elements) + self.tp_rank * self.gate_elements
        else:
            counts = [indices.numel()]
            if self.tp_size > 1:
                row = indices // self.columns
                indices = indices + (row * (self.tp_size - 1) + self.tp_rank) * self.columns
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
        sharded = attrs.get("tensor_model_parallel", False) and attrs.get("parallel_mode") != "duplicated"
        size, rank = (self.tp_size, self.tp_rank) if sharded else (1, 0)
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
        return ExpertCoordinates(size, rank, columns, gate_elements)

    def megatron_to_hf(self, tensor):
        from ..megatron_to_hf import convert_to_hf
        from ..update_weight.common import _merge_param_partitions

        attrs = self.info.attrs
        sharded = attrs.get("tensor_model_parallel", False) and attrs.get("parallel_mode") != "duplicated"
        if sharded and self.tp_size > 1:
            stride = attrs.get("partition_stride", 1)
            if stride != 1 and not (stride == 2 and "linear_fc1" in self.info.name):
                raise ValueError(f"Unsupported sparse partition stride {stride}: {self.info.name}")
            missing = torch.full_like(tensor, float("nan"))
            partitions = [missing] * self.tp_size
            partitions[self.tp_rank] = tensor
            tensor = _merge_param_partitions(
                self.info.name,
                partitions,
                attrs["partition_dim"],
                attrs.get("partition_sections"),
            )
        converted = convert_to_hf(self.args, self.model_name, self.info.name, tensor, quantization_config=None)
        result = {}
        for name, value in converted:
            if name in result or value.dtype != tensor.dtype:
                raise ValueError(f"Unsupported sparse conversion output: {name} (duplicate name or dtype change)")
            result[name] = value
        return result


class SparseHFExporter:
    """Share native VIME conversion between full seeds and sparse probes."""

    def __init__(self, args, model, *, model_name, quantization_config):
        if quantization_config is not None:
            raise ValueError("VIME sparse coordinate conversion requires unquantized floating weights")
        if getattr(args, "dspark_enabled", False) or getattr(args, "enable_mtp_training", False):
            raise ValueError("VIME sparse coordinate conversion does not support draft/MTP weights")
        from ..update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect

        self.args = args
        self.model = model
        self.model_name = model_name
        self.direct = HfWeightIteratorDirect(args, model, model_name, quantization_config=None)
        self.param_infos = [info for bucket in self.direct.megatron_local_param_info_buckets for info in bucket]
        self.param_infos.sort(key=lambda info: info.name)

    def local_weights(self):
        from ..update_weight.common import named_params_and_buffers

        return dict(named_params_and_buffers(self.args, self.model))

    def get_hf_weight_chunks(self):
        # Export the live model, never a possibly stale training CPU backup.
        yield from self.direct.get_hf_weight_chunks(self.local_weights())
