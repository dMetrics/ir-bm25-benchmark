import nltk
import spacy

nltk.download("punkt_tab")

nlp = spacy.blank("en")
nlp.add_pipe("sentencizer")


def get_nltk_num_tokens(content: str):
    return len(nltk.word_tokenize(content))


def get_spacy_num_tokens(content: str):
    return len(nlp(content))


WORD_TOKENIZERS = {"nltk": get_nltk_num_tokens, "spacy": get_spacy_num_tokens}
