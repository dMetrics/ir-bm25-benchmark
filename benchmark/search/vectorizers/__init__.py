from typing import Union

from .. import ONNXModel, Vectorizer

AVAILABLE_VECTORIZERS = {
    "stella-400m-onnx"
}


def get_vectorizer(name: str, **vectorizer_kwargs) -> Union[Vectorizer, ONNXModel]:
    if name == "stella-400m-onnx":
        from .stella import STELLA_ONNX

        vectorizer_kwargs["model_path"] = "dunzhang/stella_en_400M_v5"
        vectorizer_kwargs["hf_filename"] = "onnx/model.onnx"
        vectorizer_kwargs["revision"] = "refs/pr/3"
        vectorizer_kwargs["hf_optional_filenames"] = ["onnx/model.onnx_data"]

        return STELLA_ONNX(**vectorizer_kwargs)
    else:
        raise RuntimeError(f"No vectorizer for name: {name}")
