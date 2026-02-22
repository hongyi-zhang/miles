import dataclasses

from miles.utils import megatron_bridge_utils
from miles.utils.iter_utils import chunk_named_params_by_size

from ..megatron_to_hf import postprocess_hf_param, quantize_params
from ..misc_utils import strip_param_name_prefix
from .hf_weight_iterator_base import HfWeightIteratorBase


class HfWeightIteratorBridge(HfWeightIteratorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        from megatron.bridge import AutoBridge

        import miles_plugins.megatron_bridge  # noqa: F401

        self._bridge = AutoBridge.from_hf_pretrained(self.args.hf_checkpoint, trust_remote_code=True)

    def get_hf_weight_chunks(self, megatron_local_weights):
        renamed_megatron_local_weights = {strip_param_name_prefix(k): v for k, v in megatron_local_weights.items()}
        with megatron_bridge_utils.patch_megatron_model(self.model):
            conversion_tasks = self._bridge.get_conversion_tasks(self.model)
            conversion_tasks = _process_conversion_tasks(conversion_tasks, renamed_megatron_local_weights)

            named_weights = self._bridge.export_hf_weights(self.model, cpu=False, conversion_tasks=conversion_tasks)
            named_weights = self._iter_postprocessed_named_weights(named_weights)
            yield from chunk_named_params_by_size(named_weights, chunk_size=self.args.update_weight_buffer_size)

    def _iter_postprocessed_named_weights(self, named_weights):
        # The bridge exports weights following conversion task order, which keeps outputs
        # from the same Megatron parameter contiguous. We stream group-by-group to avoid
        # materializing full model weights in host memory.
        current_megatron_param_name = None
        converted_named_tensors = []

        for hf_param_name, weight, megatron_param_name in named_weights:
            processed_weight = postprocess_hf_param(
                args=self.args,
                megatron_param_name=megatron_param_name,
                hf_param_name=hf_param_name,
                param=weight,
            )

            if current_megatron_param_name is None:
                current_megatron_param_name = megatron_param_name

            if megatron_param_name != current_megatron_param_name:
                yield from self._finalize_converted_group(current_megatron_param_name, converted_named_tensors)
                converted_named_tensors = []
                current_megatron_param_name = megatron_param_name

            converted_named_tensors.append((hf_param_name, processed_weight))

        if converted_named_tensors:
            yield from self._finalize_converted_group(current_megatron_param_name, converted_named_tensors)

    def _finalize_converted_group(self, megatron_param_name, converted_named_tensors):
        if self.quantization_config is not None:
            converted_named_tensors = quantize_params(
                args=self.args,
                megatron_name=megatron_param_name,
                converted_named_params=converted_named_tensors,
                quantization_config=self.quantization_config,
            )
        yield from converted_named_tensors


def _process_conversion_tasks(vanilla_conversion_tasks, new_weight_dict):
    def _handle_one(task):
        if task.param_weight is None:
            return task

        weight_dict_key = f"vp_stages.{task.vp_stage}.{task.param_name}"
        assert (
            weight_dict_key in new_weight_dict
        ), f"{weight_dict_key=} not in new_weight_dict ({task.vp_stage=}, {task.param_name=}, {list(new_weight_dict)=})"

        new_param_weight = new_weight_dict[weight_dict_key]
        new_param_weight = new_param_weight.cuda()
        return dataclasses.replace(task, param_weight=new_param_weight)

    return _MapWithLen(_handle_one, vanilla_conversion_tasks)


class _MapWithLen:
    def __init__(self, fn, xs):
        self.fn = fn
        self.xs = xs

    def __len__(self):
        return len(self.xs)

    def __iter__(self):
        for x in self.xs:
            yield self.fn(x)
