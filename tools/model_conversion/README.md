# Model conversion and publishing

Code for converting models to ONNX and optimizing them.

## Usage

### Export Silero VAD

```bash
cd tools/model_conversion && uv run export_silero_vad.py path/to/destination.onnx
```

### Export Smart Turn V3

```bash
cd tools/model_conversion && uv run export_smart_turn.py path/to/destination.onnx
```

Pass `--precision float` to export the floating-point model instead of the default int8-quantized one:

```bash
cd tools/model_conversion && uv run export_smart_turn.py --precision float path/to/destination.onnx
```
