import onnx
from onnxconverter_common import float16

DEFAULT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]


def convert_to_float_16(input_model_path: str, output_model_path: str):
    model = onnx.load(input_model_path)
    model_fp16 = float16.convert_float_to_float16(model)
    onnx.save(model_fp16, output_model_path)
