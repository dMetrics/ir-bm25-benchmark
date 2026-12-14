import json
import sys
import time
from functools import partial
from itertools import islice

import manticoresearch
import typer
from manticoresearch.rest import ApiException
from wasabi import msg
from benchmark.search import Vectorizer, TextType
from benchmark.search.vectorizers import get_vectorizer

vectorizer: Vectorizer = get_vectorizer("stella-400m-onnx")

def take(n, iterable):
    return list(islice(iterable, n))


def read_data(data_file: str):
    with open(data_file) as corpus_file:
        corpus = corpus_file.readlines()
        for example in corpus:
            data = json.loads(example)
            yield data

def get_vectors(text:str):
    vectorizer: Vectorizer = get_vectorizer("stella-400m-onnx")
    vec = vectorizer.encode(text, text_type=TextType.DOCUMENT)
    return vec

def enrich_with_vectors(batch):
    docs_with_vectors = {}
    embed_texts = [
        " ".join([document[1], document[2]])
        for  document in batch
    ]

    embeddings = vectorizer.encode_batch(embed_texts, text_type=TextType.DOCUMENT)

    for document, embedding in zip(batch, embeddings):
        #updated_docs = document + (embedding,)
        docs_with_vectors[document[0]]= embedding.tolist()

    return docs_with_vectors

def prepare(data_file: str,
            index_name: str,
            stop_words: str = 'en',
            index_es_like: bool = False,
            index_exists: bool = False,
            insert_batch_size: int = 10000,
            host: str = "http://research-01.dmetrics.internal:9308"):
    print(f"batch size is {insert_batch_size}")
    configuration = manticoresearch.Configuration(host=host)
    with manticoresearch.ApiClient(configuration) as api_client:
        raw_response = True

        if not index_exists:
            # Create an instance of the API class
            api_instance = manticoresearch.UtilsApi(api_client)
            body = "CREATE TABLE IF NOT EXISTS {}(_id string, title text, content text, url string, vector float_vector  knn_type='hnsw' knn_dims='1024' hnsw_similarity='COSINE') " \
                       "stopwords='{}' " \
                       "index_exact_words='1' " \
                       "html_strip='1'" \
                       "engine='columnar'" \
                       "blend_chars='+,&,-'" \
                       "blend_mode='trim_all,trim_head, trim_tail'" \
                       "morphology='lemmatize_en_all,libstemmer_en'" \
                       "stopwords_unstemmed='1'" \
                       "optimize_cutoff='1'" \
                    .format(index_name, stop_words)

            try:
                # Perform SQL requests
                api_response = api_instance.sql(body, raw_response=raw_response)
                msg.info(api_response)
            except ApiException as e:
                msg.fail("Exception when calling UtilsApi->sql: %s\n" % e)


        # Create an instance of the API class
        api_instance = manticoresearch.IndexApi(api_client)
        batches = iter(partial(take, insert_batch_size, iter(read_data(data_file))), [])
        start_time = time.time()


        for batch_index, docs in enumerate(batches):
            batch_rows = [
                (doc.get("_id", ""), doc.get("title", ""), doc.get("text", ""))
                for doc in docs
            ]

            vec_dict = enrich_with_vectors(batch_rows)
            try:
                prepped_docs = [{
                    "insert": {
                        "index": index_name,
                        # "id": doc["_id"],
                        "doc": {
                            "_id": doc["_id"],
                            "title": doc["title"],
                            "content": doc["text"],
                            "url": doc["metadata"]["url"],
                            "vector": vec_dict[doc["_id"]]
                        }
                    }
                } for doc in docs]
                msg.info("Batch {} with {} docs! ".format(batch_index, len(prepped_docs)))
                api_response = api_instance.bulk('\n'.join(map(json.dumps, prepped_docs)))
                # msg.info(api_response)
            except ApiException as e:
                msg.fail("Exception when calling IndexApi->insert: %s\n" % e)

        # Optimize index to prevent possible IDF miscalculation
        api_instance = manticoresearch.UtilsApi(api_client)
        body = "FLUSH RAMCHUNK {}".format(index_name)
        api_instance.sql(body, raw_response=raw_response)
        # Give time to Manticore for flush completing
        time.sleep(5)
        body = "OPTIMIZE INDEX {} OPTION cutoff=1, sync=1".format(index_name)
        api_instance.sql(body, raw_response=raw_response)

        msg.info("Documents inserted in {}s".format(time.time() - start_time))


if __name__ == "__main__":
    typer.run(prepare)
