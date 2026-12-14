"""
Generate stella-400m document embeddings for a BEIR corpus once and save them to a single .npy file,
so prepare_hybrid.py (and any other engine) can load them instead of re-embedding.

Output: float32 array of shape (num_docs, 1024); row i is the embedding of line i of corpus.jsonl
(text = title + " " + text, encoded as TextType.DOCUMENT, same as the ClickHouse/Manticore prepare scripts).

Resumable: progress is tracked in <output>.progress; re-run the same command to continue.

Devices: on Apple Silicon `--device auto` uses the Mac GPU (PyTorch MPS, ~4x faster than ONNX on CPU).
The PyTorch and ONNX models give the same vectors (cosine 1.0), truncated at the same 512 tokens.
"""
import json
import os
import time

from enum import Enum

import numpy as np
import torch
import typer
from tqdm import tqdm
from wasabi import msg

from benchmark.search import TextType
from benchmark.search.vectorizers import get_vectorizer

VECTOR_DIMS = 1024
MAX_TOKENS = 512  # same truncation as the ONNX vectorizer used by the other prepare scripts


class Device(str, Enum):
    auto = "auto"
    mps = "mps"    # Apple Silicon GPU (PyTorch)
    cuda = "cuda"  # NVIDIA GPU (PyTorch)
    cpu = "cpu"    # ONNX Runtime on CPU (benchmark.search stella-400m-onnx)


def resolve_device(device: Device) -> str:
    if device != Device.auto:
        return device.value
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TorchStella:
    """stella-400m via sentence-transformers on a GPU. xformers attention is off (not available on MPS)."""

    def __init__(self, device: str):
        from sentence_transformers import SentenceTransformer
        self._device = device
        self._model = SentenceTransformer(
            "dunzhang/stella_en_400M_v5", device=device, trust_remote_code=True,
            config_kwargs={"use_memory_efficient_attention": False, "unpad_inputs": False},
        )
        self._model.max_seq_length = MAX_TOKENS

    def get_tokenizer(self):
        return self._model.tokenizer

    def encode_batch(self, texts, text_type=TextType.DOCUMENT):
        with torch.inference_mode():
            return self._model.encode(texts, batch_size=len(texts), convert_to_numpy=True)


def load_encoder(device: str):
    if device == "cpu":
        return get_vectorizer("stella-400m-onnx")
    return TorchStella(device)


def read_texts(data_file: str):
    with open(data_file) as f:
        for line in f:
            doc = json.loads(line)
            yield f"{doc.get('title', '')} {doc.get('text', '')}".strip()


def embed(
        data_file: str,
        output_file: str = "",
        batch_size: int = 16,
        chunk_size: int = 2048,
        device: Device = Device.auto,
):
    """
    Embed every document of DATA_FILE (BEIR corpus.jsonl) in batches and save to OUTPUT_FILE
    (default: <corpus dir>/stella_400m_embeddings.npy).

    Within each chunk of `chunk_size` docs, texts are sorted by length before batching so each batch
    pads to a similar length (much faster than corpus order); results are written back in corpus order.
    """
    output_file = output_file or os.path.join(os.path.dirname(data_file), "stella_400m_embeddings.npy")
    progress_file = output_file + ".progress"

    texts = list(read_texts(data_file))
    n = len(texts)
    device_name = resolve_device(device)
    msg.info(f"{n} documents in {data_file}, device={device_name}, batch_size={batch_size}")

    done = 0
    if os.path.exists(output_file) and os.path.exists(progress_file):
        arr = np.lib.format.open_memmap(output_file, mode="r+")
        if arr.shape != (n, VECTOR_DIMS):
            msg.fail(f"{output_file} has shape {arr.shape}, expected {(n, VECTOR_DIMS)}. Delete it to start over.")
            raise typer.Exit(1)
        done = int(open(progress_file).read().strip() or 0)
        msg.info(f"Resuming from document {done}")
    elif os.path.exists(output_file):
        msg.good(f"{output_file} already exists and is complete. Delete it to regenerate.")
        return
    else:
        arr = np.lib.format.open_memmap(output_file, mode="w+", dtype=np.float32, shape=(n, VECTOR_DIMS))
        open(progress_file, "w").write("0")

    vectorizer = load_encoder(device_name)
    tokenizer = vectorizer.get_tokenizer()

    start = time.time()
    with tqdm(total=n, initial=done, desc="embedding", unit="doc") as bar:
        for chunk_start in range(done, n, chunk_size):
            chunk = texts[chunk_start:chunk_start + chunk_size]
            lengths = [len(ids) for ids in tokenizer(chunk, truncation=True, max_length=MAX_TOKENS)["input_ids"]]
            order = np.argsort(lengths)
            out = np.empty((len(chunk), VECTOR_DIMS), dtype=np.float32)
            for b in range(0, len(chunk), batch_size):
                idx = order[b:b + batch_size]
                out[idx] = vectorizer.encode_batch([chunk[i] for i in idx], text_type=TextType.DOCUMENT)
                bar.update(len(idx))
            arr[chunk_start:chunk_start + len(chunk)] = out
            arr.flush()
            open(progress_file, "w").write(str(chunk_start + len(chunk)))

    del arr
    os.remove(progress_file)
    msg.good(f"Saved {n} x {VECTOR_DIMS} embeddings to {output_file} in {time.time() - start:.1f}s")


if __name__ == "__main__":
    typer.run(embed)
