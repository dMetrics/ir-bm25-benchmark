from typing import List

import torch
from numpy import ndarray
from sentence_transformers import SentenceTransformer

from ... import TextType, TransformersVectorizer
from ... utils import torch_utils

DEFAULT_MODEL = "dunzhang/stella_en_1.5B_v5"
ALLOWED_MODELS = {"dunzhang/stella_en_1.5B_v5", "dunzhang/stella_en_400M_v5"}


class STELLA(TransformersVectorizer):
    def __init__(
        self, model_path: str = DEFAULT_MODEL, device: str = torch_utils.DEFAULT_DEVICE
    ):
        super().__init__(model_path, device, ALLOWED_MODELS)

        if device == "cpu":
            if model_path == "dunzhang/stella_en_1.5B_v5":
                raise RuntimeError(
                    "Cannot run this model on CPU because it requires flash-attn installed and we cannot do it on CPU!"
                )

            # TODO: Requires `xformers` to be installed. Cannot install unless CUDA on machine.
            config_kwargs = {
                "use_memory_efficient_attention": False,
                "unpad_inputs": False,
            }
        else:
            config_kwargs = None

        self._model = SentenceTransformer(
            model_path,
            device=device,
            trust_remote_code=True,
            config_kwargs=config_kwargs,
        )

    def encode_batch(
        self, texts: List[str], text_type: TextType = TextType.QUERY
    ) -> ndarray:
        with torch.inference_mode():
            if text_type == TextType.QUERY:
                embeddings = self._model.encode(texts, prompt_name="s2p_query")
            elif text_type == TextType.DOCUMENT:
                embeddings = self._model.encode(texts)
            else:
                raise RuntimeError(f"Unrecognized text type: {text_type}!")

            return embeddings

    def get_tokenizer(self):
        return self._model.tokenizer
