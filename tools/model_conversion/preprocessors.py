from typing import Final

import numpy as np
import onnx  # type: ignore[unresolved-import]
import onnxscript  # type: ignore[unresolved-import]
from onnx import TensorProto, helper, numpy_helper  # type: ignore[unresolved-import]
from onnxscript import opset20 as opset  # type: ignore[unresolved-import]
from transformers.audio_utils import mel_filter_bank

# pyright: reportInvalidTypeForm=false

BATCH_SIZE: Final = "batch_size"
PCM_SAMPLES: Final = "pcm_samples"
PCM_SAMPLES_OVER_THREE: Final = "pcm_samples / 3"
SMART_TURN_FEATURE_BINS: Final[int] = 80
WHISPER_N_FFT: Final[int] = 400
WHISPER_HOP_LENGTH: Final[int] = 160
WHISPER_WINDOW_SAMPLES: Final[int] = 400
WHISPER_OUTPUT_FRAMES: Final[int] = 800
WHISPER_PCM_48KHZ_SAMPLES: Final = "pcm_samples_48khz"


@onnxscript.script()
def pcm_to_f32(
    pcm: onnxscript.INT16[BATCH_SIZE, PCM_SAMPLES],
) -> onnxscript.FLOAT[BATCH_SIZE, PCM_SAMPLES]:
    """Convert PCM audio to float32."""
    # Convert int16 PCM to float32 and normalize to [-1.0, 1.0]
    return opset.Div(
        opset.Cast(pcm, to=onnxscript.FLOAT.dtype),
        opset.Cast(opset.Constant(value_float=(2**16 // 2.0) - 1.0), to=onnxscript.FLOAT.dtype),
    )


@onnxscript.script()
def pcm_48khz_to_16khz_f32(
    pcm: onnxscript.INT16[BATCH_SIZE, PCM_SAMPLES],
) -> onnxscript.FLOAT[BATCH_SIZE, PCM_SAMPLES_OVER_THREE]:
    """Convert 48kHz PCM audio to 16kHz float32."""
    downsampled_pcm = opset.Slice(
        pcm,
        starts=[0],
        ends=[9223372036854775807],
        axes=[1],
        steps=[3],
    )
    return pcm_to_f32(downsampled_pcm)


def _build_whisper_conv_weights() -> np.ndarray:
    """Build real and imaginary DFT kernels for windowed 400-sample frames."""
    fft_bins = (WHISPER_N_FFT // 2) + 1
    sample_indices = np.arange(WHISPER_WINDOW_SAMPLES, dtype=np.float32)
    frequency_indices = np.arange(fft_bins, dtype=np.float32).reshape(-1, 1)
    hann_window = np.hanning(WHISPER_WINDOW_SAMPLES + 1)[:-1].astype(np.float32)
    phases = (2.0 * np.pi / WHISPER_N_FFT) * (frequency_indices * sample_indices)
    real_kernels = np.cos(phases, dtype=np.float32) * hann_window
    imaginary_kernels = -np.sin(phases, dtype=np.float32) * hann_window
    return np.concatenate([real_kernels, imaginary_kernels], axis=0)[:, None, :]


def _build_whisper_mel_filters() -> np.ndarray:
    """Build Whisper-compatible mel filter bank matrix."""
    return mel_filter_bank(
        num_frequency_bins=(WHISPER_N_FFT // 2) + 1,
        num_mel_filters=SMART_TURN_FEATURE_BINS,
        min_frequency=0.0,
        max_frequency=8_000.0,
        sampling_rate=16_000,
        norm="slaney",
        mel_scale="slaney",
    ).astype(np.float32)


def build_whisper_feature_extractor_head_onnx_model() -> onnx.ModelProto:
    """Build ONNX head that converts 48kHz PCM int16 into Whisper log-mel features."""
    conv_weights = _build_whisper_conv_weights()
    mel_filters = _build_whisper_mel_filters()
    initializers = [
        helper.make_tensor("pcm_denominator", TensorProto.FLOAT, [], [32767.0]),
        helper.make_tensor("downsample_starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("downsample_ends", TensorProto.INT64, [1], [9223372036854775807]),
        helper.make_tensor("downsample_axes", TensorProto.INT64, [1], [1]),
        helper.make_tensor("downsample_steps", TensorProto.INT64, [1], [3]),
        helper.make_tensor("reshape_to_ncl", TensorProto.INT64, [3], [0, 1, -1]),
        helper.make_tensor("reflect_pads", TensorProto.INT64, [6], [0, 0, 200, 0, 0, 200]),
        helper.make_tensor("real_starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("real_ends", TensorProto.INT64, [1], [(WHISPER_N_FFT // 2) + 1]),
        helper.make_tensor("real_axes", TensorProto.INT64, [1], [1]),
        helper.make_tensor("real_steps", TensorProto.INT64, [1], [1]),
        helper.make_tensor("imag_starts", TensorProto.INT64, [1], [(WHISPER_N_FFT // 2) + 1]),
        helper.make_tensor("imag_ends", TensorProto.INT64, [1], [WHISPER_N_FFT + 2]),
        helper.make_tensor("imag_axes", TensorProto.INT64, [1], [1]),
        helper.make_tensor("imag_steps", TensorProto.INT64, [1], [1]),
        helper.make_tensor("frame_starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("frame_ends", TensorProto.INT64, [1], [WHISPER_OUTPUT_FRAMES]),
        helper.make_tensor("frame_axes", TensorProto.INT64, [1], [2]),
        helper.make_tensor("frame_steps", TensorProto.INT64, [1], [1]),
        helper.make_tensor("mel_floor", TensorProto.FLOAT, [], [1e-10]),
        helper.make_tensor("ln_ten", TensorProto.FLOAT, [], [np.log(10.0)]),
        helper.make_tensor("eight", TensorProto.FLOAT, [], [8.0]),
        helper.make_tensor("four", TensorProto.FLOAT, [], [4.0]),
        helper.make_tensor("max_axes", TensorProto.INT64, [2], [1, 2]),
        numpy_helper.from_array(conv_weights, name="stft_conv_weights"),
        numpy_helper.from_array(mel_filters, name="mel_filters"),
    ]
    inputs = [
        helper.make_tensor_value_info(
            "pcm",
            TensorProto.INT16,
            [BATCH_SIZE, WHISPER_PCM_48KHZ_SAMPLES],
        )
    ]
    outputs = [
        helper.make_tensor_value_info(
            "input_features",
            TensorProto.FLOAT,
            [BATCH_SIZE, SMART_TURN_FEATURE_BINS, WHISPER_OUTPUT_FRAMES],
        )
    ]
    nodes = [
        helper.make_node("Cast", ["pcm"], ["pcm_f32"], to=TensorProto.FLOAT),
        helper.make_node("Div", ["pcm_f32", "pcm_denominator"], ["pcm_norm"]),
        helper.make_node(
            "Slice",
            ["pcm_norm", "downsample_starts", "downsample_ends", "downsample_axes", "downsample_steps"],
            ["pcm_16khz"],
        ),
        helper.make_node("Reshape", ["pcm_16khz", "reshape_to_ncl"], ["pcm_ncl"]),
        helper.make_node("Pad", ["pcm_ncl", "reflect_pads"], ["pcm_centered"], mode="reflect"),
        helper.make_node(
            "Conv",
            ["pcm_centered", "stft_conv_weights"],
            ["stft_channels"],
            strides=[WHISPER_HOP_LENGTH],
        ),
        helper.make_node(
            "Slice", ["stft_channels", "real_starts", "real_ends", "real_axes", "real_steps"], ["stft_real"]
        ),
        helper.make_node(
            "Slice", ["stft_channels", "imag_starts", "imag_ends", "imag_axes", "imag_steps"], ["stft_imag"]
        ),
        helper.make_node("Mul", ["stft_real", "stft_real"], ["stft_real_power"]),
        helper.make_node("Mul", ["stft_imag", "stft_imag"], ["stft_imag_power"]),
        helper.make_node("Add", ["stft_real_power", "stft_imag_power"], ["power_spectrogram_full"]),
        helper.make_node(
            "Slice",
            ["power_spectrogram_full", "frame_starts", "frame_ends", "frame_axes", "frame_steps"],
            ["power_spectrogram"],
        ),
        helper.make_node("Transpose", ["power_spectrogram"], ["power_frames"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["power_frames", "mel_filters"], ["mel_power_frames"]),
        helper.make_node("Transpose", ["mel_power_frames"], ["mel_power"], perm=[0, 2, 1]),
        helper.make_node("Max", ["mel_power", "mel_floor"], ["mel_power_clamped"]),
        helper.make_node("Log", ["mel_power_clamped"], ["mel_log_e"]),
        helper.make_node("Div", ["mel_log_e", "ln_ten"], ["mel_log10"]),
        helper.make_node("ReduceMax", ["mel_log10", "max_axes"], ["mel_log10_max"], keepdims=1),
        helper.make_node("Sub", ["mel_log10_max", "eight"], ["mel_floor_relative"]),
        helper.make_node("Max", ["mel_log10", "mel_floor_relative"], ["mel_log10_clipped"]),
        helper.make_node("Add", ["mel_log10_clipped", "four"], ["mel_shifted"]),
        helper.make_node("Div", ["mel_shifted", "four"], ["input_features"]),
    ]
    graph = helper.make_graph(nodes, "whisper_feature_extractor_head", inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 18)],
        ir_version=10,
        producer_name="brains_server_model_conversion",
    )
    return onnx.shape_inference.infer_shapes(model)
