"""Export Silero VAD ONNX model with 48kHz PCM preprocessing."""

import argparse
import urllib.request
from pathlib import Path
from typing import Final

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, utils, version_converter
from onnx.compose import merge_models
from onnx.reference import ReferenceEvaluator
from onnxscript import optimizer as onnxscript_optimizer
from preprocessors import pcm_48khz_to_16khz_f32

SILERO_VAD_MODEL_URL: Final[str] = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
)
DEFAULT_DOMAIN: Final[str] = ""
INPUT_BATCH_SIZE: Final[int] = 1
RAW_CONTEXT_SAMPLES_48KHZ: Final[int] = 192
RAW_FRAME_SAMPLES_48KHZ: Final[int] = 1536
INPUT_PCM_SAMPLES_48KHZ: Final[int] = RAW_CONTEXT_SAMPLES_48KHZ + RAW_FRAME_SAMPLES_48KHZ
SAMPLE_RATE_SHAPE: Final[tuple[int, ...]] = ()
SILERO_SAMPLE_RATE_HZ: Final[int] = 16_000


def download_silero_vad_model() -> onnx.ModelProto:
    """Download and load the Silero VAD ONNX model."""
    with urllib.request.urlopen(SILERO_VAD_MODEL_URL) as response:  # noqa: S310
        return onnx.load_from_string(response.read())


def get_default_opset(model: onnx.ModelProto) -> int:
    """Get default ONNX opset version from `model`."""
    return next(opset_import.version for opset_import in model.opset_import if opset_import.domain == DEFAULT_DOMAIN)


def prepend_preprocessor(vad_model: onnx.ModelProto) -> onnx.ModelProto:
    """Merge PCM preprocessor in front of the VAD model."""
    preprocessor_model = pcm_48khz_to_16khz_f32.to_model_proto()
    preprocessor_default_opset = get_default_opset(preprocessor_model)
    if get_default_opset(vad_model) < preprocessor_default_opset:
        vad_model = version_converter.convert_version(vad_model, preprocessor_default_opset)

    preprocessor_model.ir_version = vad_model.ir_version
    preprocessor_output_name = preprocessor_model.graph.output[0].name
    vad_input_name = vad_model.graph.input[0].name
    return merge_models(
        preprocessor_model,
        vad_model,
        io_map=[(preprocessor_output_name, vad_input_name)],
        prefix1="pre_",
        prefix2="vad_",
    )


def set_input_shape(model: onnx.ModelProto, input_name: str, shape: tuple[int | str, ...]) -> None:
    """Set a concrete shape for one model input."""
    target_input = next(tensor for tensor in model.graph.input if tensor.name == input_name)
    del target_input.type.tensor_type.shape.dim[:]
    for dimension_spec in shape:
        dimension = target_input.type.tensor_type.shape.dim.add()
        if isinstance(dimension_spec, int):
            dimension.dim_value = dimension_spec
        else:
            dimension.dim_param = dimension_spec


def set_merged_model_input_shapes(merged_model: onnx.ModelProto) -> None:
    """Set concrete input tensor shapes before optimization."""
    set_input_shape(merged_model, "pre_pcm", (INPUT_BATCH_SIZE, INPUT_PCM_SAMPLES_48KHZ))
    set_input_shape(merged_model, "vad_state", (2, INPUT_BATCH_SIZE, 128))
    set_input_shape(merged_model, "vad_sr", SAMPLE_RATE_SHAPE)


def freeze_sample_rate_input(model: onnx.ModelProto) -> None:
    """Replace `vad_sr` graph input with a constant scalar initializer."""
    input_indices_to_delete = [index for index, tensor in enumerate(model.graph.input) if tensor.name == "vad_sr"]
    for index in reversed(input_indices_to_delete):
        del model.graph.input[index]

    initializer_indices_to_delete = [
        index for index, initializer in enumerate(model.graph.initializer) if initializer.name == "vad_sr"
    ]
    for index in reversed(initializer_indices_to_delete):
        del model.graph.initializer[index]

    model.graph.initializer.append(
        helper.make_tensor(
            name="vad_sr",
            data_type=TensorProto.INT64,
            dims=[],
            vals=[SILERO_SAMPLE_RATE_HZ],
        )
    )


def freeze_pad_sizes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Replace dynamic `Pad` pads inputs with precomputed constant initializers.

    Silero's STFT padding produces the `Pad` pads tensor via a
    `ConstantOfShape` → `Concat` → `Reshape` → `Slice` → `Transpose` → `Reshape`
    chain whose values are statically computable but which the onnxscript
    optimizer does not constant-fold. Leaving the pads input dynamic prevents
    ONNX shape inference from deriving the `Pad` output shape. Evaluate each
    such pads input up-front and splice in the resulting constant so shape
    inference can complete.
    """
    dynamic_pad_inputs = [
        node.input[1] for node in model.graph.node if node.op_type == "Pad" and len(node.input) > 1 and node.input[1]
    ]
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    dynamic_pad_inputs = [name for name in dynamic_pad_inputs if name not in initializer_names]
    if not dynamic_pad_inputs:
        return model

    extracted_model = utils.Extractor(model).extract_model([], dynamic_pad_inputs)
    evaluator = ReferenceEvaluator(extracted_model)
    computed_values = evaluator.run(None, {})

    for name, value in zip(dynamic_pad_inputs, computed_values, strict=True):
        model.graph.initializer.append(numpy_helper.from_array(value.astype(np.int64), name=name))

    surviving_nodes = [
        node for node in model.graph.node if not any(output in dynamic_pad_inputs for output in node.output)
    ]
    del model.graph.node[:]
    model.graph.node.extend(surviving_nodes)
    return model


def main() -> None:
    """Run export flow and write model to disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_path", type=Path, help="Destination path for exported ONNX model.")
    arguments = parser.parse_args()
    vad_model = download_silero_vad_model()
    merged_model = prepend_preprocessor(vad_model)
    set_merged_model_input_shapes(merged_model)
    freeze_sample_rate_input(merged_model)
    partially_optimized_model = onnxscript_optimizer.optimize(merged_model)
    frozen_model = freeze_pad_sizes(partially_optimized_model)
    optimized_model = onnxscript_optimizer.optimize(frozen_model)
    onnx.checker.check_model(optimized_model)

    arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(optimized_model, arguments.output_path)


if __name__ == "__main__":
    main()
