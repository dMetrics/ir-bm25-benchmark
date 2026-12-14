import logging
import os
import sys
import time
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, List, Optional, Set, Union

import numpy as np

from .utils import onnx_utils, torch_utils

logger = logging.getLogger(__name__)


class TextType(Enum):
    DOCUMENT = 1
    QUERY = 2


class Vectorizer(ABC):
    @abstractmethod
    def encode_batch(
        self,
        texts: List[str],
        text_type: TextType = TextType.QUERY,
    ) -> np.ndarray:
        raise NotImplementedError(
            f"encode batch method not implemented in {self.__class__.__name__}!"
        )

    def encode(self, text: str, text_type: TextType = TextType.QUERY) -> np.ndarray:
        return self.encode_batch([text], text_type)[0]

    @abstractmethod
    def get_tokenizer(self):
        raise NotImplementedError(
            f"get tokenizer needs to return the tokenizer used by the vectorizer in {self.__class__.__name__}"
        )


class TransformersVectorizer(Vectorizer):
    def __init__(
        self,
        model_path: str,
        device: str = torch_utils.DEFAULT_DEVICE,
        allowed_models: Optional[Set[str]] = None,
    ):
        if allowed_models:
            assert (
                model_path in allowed_models
            ), f"{model_path} not supported by this vectorizer! Must be one of {allowed_models}"

        self._model_path = model_path
        self._device = device

        logger.info(f"Loading model {self._model_path} on device {self._device}...")


class Retriever(ABC):
    @abstractmethod
    def query_batch(self, queries: List[str]) -> List[List[str]]:
        raise NotImplementedError(
            f"query batch method not implemented in {self.__class__.__name__}!"
        )

    def query(self, query: str) -> List[str]:
        return self.query_batch([query])[0]


class Reranker(ABC):
    @abstractmethod
    def rerank_batch(
        self, queries: List[str], documents_list: List[List[str]]
    ) -> List[List[Dict]]:
        raise NotImplementedError(
            f"rerank batch method not implemented in {self.__class__.__name__}!"
        )

    def rerank(self, query: str, documents: List[str]) -> List[Dict]:
        return self.rerank_batch([query], [documents])[0]


class ONNXModel(Vectorizer, Reranker):
    def __init__(
        self,
        model_path: str,
        onnx_model_path: Optional[str] = None,
        hf_filename: Optional[str] = None,
        hf_optional_filenames: Optional[List[str]] = None,
        revision: Optional[str] = None,
        providers: List[str] = onnx_utils.DEFAULT_PROVIDERS,
        allowed_models: Optional[Set[str]] = None,
    ):
        if allowed_models:
            assert (
                model_path in allowed_models
            ), f"{model_path} not supported by this vectorizer! Must be one of {allowed_models}"

        import onnxruntime
        import torch
        from onnxruntime import GraphOptimizationLevel, SessionOptions

        self._model_path = model_path

        if not onnx_model_path:
            from huggingface_hub import hf_hub_download

            self._onnx_model_path = hf_hub_download(
                repo_id=model_path, filename=hf_filename, revision=revision
            )

            if hf_optional_filenames:
                try:
                    for hf_optional_filename in hf_optional_filenames:
                        _ = hf_hub_download(
                            repo_id=model_path,
                            filename=hf_optional_filename,
                            revision=revision,
                        )
                except Exception as e:
                    pass
        else:
            self._onnx_model_path = onnx_model_path

        self._session_options = SessionOptions()
        self._session_options.log_severity_level = int(
            os.environ.get("ONNX_LOG_SEVERITY_LEVEL", 3)  # Only errors, ignore warnings
        )
        self._session_options.graph_optimization_level = (
            GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self._session_options.inter_op_num_threads = int(
            os.environ.get("ONNX_INTER_OP_NUM_THREADS", 1)
        )
        self._session_options.intra_op_num_threads = int(
            os.environ.get("ONNX_INTRA_OP_NUM_THREADS", 1)
        )
        self._session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self._providers = providers

    def load(self):
        from onnxruntime import InferenceSession

        logger.info(
            f"Loading model {self._model_path} ({self._onnx_model_path}) on providers {self._providers}..."
        )

        self._model = InferenceSession(
            self._onnx_model_path,
            sess_options=self._session_options,
            providers=self._providers,
        )
