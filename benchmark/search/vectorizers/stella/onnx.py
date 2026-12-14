import logging
from typing import Dict, List, Optional

from numpy import ndarray
from transformers import AutoTokenizer

from ... import ONNXModel, TextType
from ...utils.onnx_utils import DEFAULT_PROVIDERS

DEFAULT_MODEL = "dunzhang/stella_en_1.5B_v5"
ALLOWED_MODELS = {"dunzhang/stella_en_1.5B_v5", "dunzhang/stella_en_400M_v5"}

logger = logging.getLogger(__name__)


class STELLA_ONNX(ONNXModel):
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        onnx_model_path: Optional[str] = None,
        hf_filename: Optional[str] = None,
        hf_optional_filenames: Optional[List[str]] = None,
        revision: Optional[str] = None,
        providers: List[str] = DEFAULT_PROVIDERS,
        max_length: int = 512,
    ):
        super().__init__(
            model_path=model_path,
            onnx_model_path=onnx_model_path,
            hf_filename=hf_filename,
            hf_optional_filenames=hf_optional_filenames,
            revision=revision,
            providers=providers,
            allowed_models=ALLOWED_MODELS,
        )

        self.load()
        self._max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._query_prompt = "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery: "

    def encode_batch(
        self, texts: List[str], text_type: TextType = TextType.QUERY
    ) -> ndarray:
        if text_type == TextType.QUERY:
            input_text = self._tokenizer(
                [self._query_prompt + text for text in texts],
                return_tensors="pt",
                padding=True,
                truncation=True,
                return_token_type_ids=True,
                max_length=self._max_length,
            )
            inputs = {
                "input_ids": input_text["input_ids"].cpu().numpy(),
                "attention_mask": input_text["attention_mask"].cpu().numpy(),
            }

            # HACK: The smaller model requires this for some unknown reason.
            if self._model_path == "dunzhang/stella_en_400M_v5":
                inputs["token_type_ids"] = input_text["token_type_ids"].cpu().numpy()

            outputs = self._model.run(None, inputs)
        elif text_type == TextType.DOCUMENT:
            input_text = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self._max_length,
            )
            inputs = {
                "input_ids": input_text["input_ids"].cpu().numpy(),
                "attention_mask": input_text["attention_mask"].cpu().numpy(),
            }

            # HACK: The smaller model requires this for some unknown reason.
            if self._model_path == "dunzhang/stella_en_400M_v5":
                inputs["token_type_ids"] = input_text["token_type_ids"].cpu().numpy()

            outputs = self._model.run(None, inputs)
        else:
            raise RuntimeError(f"Unrecognized text type: {text_type}!")

        return outputs[0]

    def rerank_batch(
        self, queries: List[str], documents_list: List[List[str]]
    ) -> List[List[Dict]]:
        raise RuntimeError(
            "This model is only a vectorizer! Cannot be used as a reranker!"
        )

    def get_tokenizer(self):
        return self._tokenizer
