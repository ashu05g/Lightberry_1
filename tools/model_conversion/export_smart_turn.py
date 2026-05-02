"""Export Smart Turn V3 ONNX model with Whisper feature preprocessing head."""

import argparse
import urllib.request
from pathlib import Path
from typing import Final

import onnx
from onnx import version_converter
from onnx.compose import merge_models
from onnxscript import optimizer as onnxscript_optimizer
from preprocessors import build_whisper_feature_extractor_head_onnx_model

SMART_TURN_MODEL_URLS: Final[dict[str, str]] = {
    "int8": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
    "float": "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-gpu.onnx",
}
DEFAULT_PRECISION: Final[str] = "int8"
DEFAULT_DOMAIN: Final[str] = ""
INPUT_BATCH_SIZE: Final[int] = 1
SMART_TURN_FEATURE_BINS: Final[int] = 80
SMART_TURN_FEATURE_FRAMES: Final[int] = 800
SMART_TURN_PCM_SAMPLES_48KHZ: Final[int] = 384_000


def download_smart_turn_model(precision: str) -> onnx.ModelProto:
    """Download and load the Smart Turn V3 ONNX model at the given `precision`."""
    with urllib.request.urlopen(SMART_TURN_MODEL_URLS[precision]) as response:  # noqa: S310
        return onnx.load_from_string(response.read())


def get_default_opset(model: onnx.ModelProto) -> int:
    """Get default ONNX opset version from `model`."""
    return next(opset_import.version for opset_import in model.opset_import if opset_import.domain == DEFAULT_DOMAIN)


def prepend_preprocessor(smart_turn_model: onnx.ModelProto) -> onnx.ModelProto:
    """Merge Whisper feature preprocessor in front of Smart Turn model."""
    preprocessor_model = build_whisper_feature_extractor_head_onnx_model()
    preprocessor_default_opset = get_default_opset(preprocessor_model)
    if get_default_opset(smart_turn_model) < preprocessor_default_opset:
        smart_turn_model = version_converter.convert_version(smart_turn_model, preprocessor_default_opset)

    preprocessor_model.ir_version = smart_turn_model.ir_version
    preprocessor_output_name = preprocessor_model.graph.output[0].name
    smart_turn_input_name = smart_turn_model.graph.input[0].name
    return merge_models(
        preprocessor_model,
        smart_turn_model,
        io_map=[(preprocessor_output_name, smart_turn_input_name)],
        prefix1="pre_",
        prefix2="smart_turn_",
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
    set_input_shape(merged_model, "pre_pcm", (INPUT_BATCH_SIZE, SMART_TURN_PCM_SAMPLES_48KHZ))


def main() -> None:
    """Run export flow and write model to disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_path", type=Path, help="Destination path for exported ONNX model.")
    parser.add_argument(
        "--precision",
        choices=sorted(SMART_TURN_MODEL_URLS),
        default=DEFAULT_PRECISION,
        help="Source model precision to export (default: %(default)s).",
    )
    arguments = parser.parse_args()
    smart_turn_model = download_smart_turn_model(arguments.precision)
    merged_model = prepend_preprocessor(smart_turn_model)
    set_merged_model_input_shapes(merged_model)
    optimized_model = onnxscript_optimizer.optimize(merged_model)
    onnx.checker.check_model(optimized_model)

    arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(optimized_model, arguments.output_path)


if __name__ == "__main__":
    main()
