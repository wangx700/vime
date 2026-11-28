"""Sparse-coordinate probes backed by VIME's existing full HF converter."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .coordinate_replay import CoordinateRecorder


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
    recording_args: object | None = None

    def _shard_topology(self):
        attrs = self.info.attrs
        if attrs.get("tensor_model_parallel", False) and attrs.get("parallel_mode") != "duplicated":
            return self.tp_size, self.tp_rank
        return 1, 0

    def discover_slots(self, param):
        slots, plans = self.record_outputs(param, CoordinateRecorder(), 0)
        return slots, plans.get(0) if plans is not None else None

    @torch.inference_mode(False)
    def record_outputs(self, param, recorder, owner):
        source = torch.full(tuple(param.shape), float("nan"), dtype=param.dtype, device=param.device)
        recorder.begin(source, owner)
        with recorder:
            merged = self._merge_shards(source)
            outputs = self._convert_to_hf(merged, self.recording_args)
        slots = [(name, tuple(value.shape)) for name, value in outputs.items()]
        return slots, recorder.finish(outputs.values())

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
        elif attrs.get("partition_sections") is not None:
            tensor.partition_sections = attrs["partition_sections"]
        return tensor

    def _convert_to_hf(self, tensor, args=None):
        from ..megatron_to_hf import convert_to_hf

        converted = convert_to_hf(
            self.args if args is None else args, self.model_name, self.info.name, tensor, quantization_config=None
        )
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
