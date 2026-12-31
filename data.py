"""Loads the IMDb reviews exactly as the original notebook does, and encodes new text the same way."""
import functools

import numpy as np
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence

VOCAB = 10000      # most common words kept; every other word becomes UNKNOWN
MAXLEN = 500       # words the original notebook reads per review
START, UNKNOWN, OFFSET = 1, 2, 3
VALIDATION = 5000  # the last 20% of the training file, the same rows as validation_split=0.2
PUNCTUATION = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'


@functools.lru_cache(maxsize=1)
def load():
    """Returns {'train', 'val', 'test'}, each a (list of word-id lists, labels) pair."""
    (x, y), (x_test, y_test) = imdb.load_data(num_words=VOCAB)
    return {
        "train": (x[:-VALIDATION], y[:-VALIDATION].astype("float32")),
        "val": (x[-VALIDATION:], y[-VALIDATION:].astype("float32")),
        "test": (x_test, y_test.astype("float32")),
    }


def pad(reviews, maxlen=MAXLEN):
    """Cuts to the LAST maxlen words and pads the front with zeros, as in the notebook."""
    return sequence.pad_sequences(reviews, maxlen=maxlen)


@functools.lru_cache(maxsize=1)
def word_index():
    return imdb.get_word_index()


def tokenize(text):
    text = text.replace("\u2019", "'")  # pasted text often has curly apostrophes
    return text.lower().translate(str.maketrans(PUNCTUATION, " " * len(PUNCTUATION))).split()


def encode(text):
    index = word_index()
    ids = [index.get(word, VOCAB) + OFFSET for word in tokenize(text)]
    return [START] + [i if i < VOCAB else UNKNOWN for i in ids]


def accuracy(probability, labels):
    return float(np.mean((np.asarray(probability) > 0.5) == (np.asarray(labels) > 0.5)))
