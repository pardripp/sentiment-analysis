<div align="center">

# Movie Review Sentiment Analysis

**Paste a movie review and get a verdict, a score out of 100, and the words that decided it.**

[![Live demo](https://img.shields.io/badge/demo-live-1f5fbf)](https://pardripp.github.io/sentiment-analysis/)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-f7931e?logo=scikitlearn&logoColor=white)
![Test accuracy 90.4%](https://img.shields.io/badge/test%20accuracy-90.4%25-1a7f37)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

[**Try the live demo**](https://pardripp.github.io/sentiment-analysis/) · [Results](#results) · [Error analysis](#error-analysis) · [Getting started](#getting-started)

<img src="docs/demo.png" width="680" alt="The demo scoring a review 99 out of 100, with positive words highlighted in blue and negative words in red">

</div>

## Overview

This project classifies movie reviews as positive or negative and explains each decision. It compares
five models on the 50,000-review IMDb dataset, from a simple recurrent network to an LSTM, and
runs three of them live in the browser.

**Key findings**

- **A simple model won.** Counting words and word pairs reached **90.4%** test accuracy, ahead of every
  neural network tested.
- **The first result was partly luck.** The original RNN scored 81.48%. Over five random seeds it ranged from 74.7% to 83.2%.
- **High accuracy hides a blind spot.** The best model read all 160 "not bad" test sentences as negative.

## Features

- **Verdict and score:** a score from 0 (surely negative) to 100 (surely positive).
- **Explanations:** highlights the words that pushed the score up or down.
- **Model comparison:** shows the word counter, the LSTM and the original RNN side by side.
- **Private by design:** the models run in the browser in plain JavaScript, so reviews never leave the device.
- **Reproducible:** fixed seeds, and one script that rebuilds every number, chart and model.

## Results

Accuracy on the 25,000 test reviews:

| Model | Mean | Range | Runs |
|---|---|---|---|
| **Word counts** (TF-IDF and logistic regression) | **90.4%** | | 1 |
| LSTM | 87.0% | 86.9 to 87.0% | 3 |
| GRU | 86.5% | 86.4 to 86.7% | 3 |
| Bidirectional GRU | 86.3% | 85.5 to 87.2% | 3 |
| Original RNN | 79.7% | 74.7 to 83.2% | 5 |

![Test accuracy of every training run, by model](docs/results.png)

Words such as "awful" and "wonderful" carry most of the signal in long reviews. With 20,000 training
reviews, the networks did not gain enough from word order to make up the difference.

### Overfitting

![Training and validation accuracy for the original RNN and the LSTM](docs/training.png)

The original RNN's training accuracy keeps climbing while its validation accuracy stalls or falls. Its best epoch ranged
from 1 to 5. Keeping the best epoch instead of the last raises its mean to 81.7%. The LSTM is far more
stable between runs.

### Can the score be trusted?

The final score comes from the word counter, the most accurate model. On the 5,000 validation reviews, it matched reality closely:

| Score | Reviews | Actually positive |
|---|---|---|
| 0 to 20 | 1,881 | 3% |
| 20 to 40 | 436 | 23% |
| 40 to 60 | 365 | 47% |
| 60 to 80 | 442 | 73% |
| 80 to 100 | 1,876 | 97% |

It measures how sure the model is, not how good the movie is.

## Error analysis

![Share of short test sentences each model reads correctly](docs/stress.png)

**Negation.** The models were tested on 528 short template sentences. The LSTM and the word counter
got none of the 160 "not bad" sentences right. The data partly explains this: only 28% of the 135 test
reviews that contain "not bad" are positive.

**Sarcasm.** On 20 sarcastic lines, such as "I loved the part where it ended", accuracy was 20% for the
word counter, 40% for the LSTM and 53% for the original RNN. The same opinions said plainly scored 95%,
100% and 82%. This is a small set written for this project, so it shows a weakness rather than measuring it.

**Long reviews.** The networks read the last 500 words. For the 1,925 test reviews longer than that:

| Text used | Original RNN | LSTM | Word counts |
|---|---|---|---|
| Last 500 words | 77.4% | 84.5% | 89.0% |
| First 500 words | 69.0% | 79.7% | 87.1% |
| Whole review | 77.3% | 84.5% | 90.2% |

The ending matters most, so cutting the start costs the networks almost nothing.

## How it works

1. **Prepare the text.** Reviews become lists of word ids, using the 10,000 most common words.
2. **Split the data.** 20,000 reviews for training, 5,000 for validation and 25,000 for the final test.
3. **Train.** Each network is trained several times with different seeds. The word counter is tuned over eight settings.
4. **Choose on validation data only.** The three stronger networks were almost tied (87.1 to 87.3%), so the LSTM is a narrow choice.
5. **Explain.** The word counter's score is a sum, so each word's share is exact. For the networks, a word's
   effect is how far the score moves when that word is hidden.
6. **Export.** The models are packed into one file for the browser. On 400 sampled test reviews, the
   browser and Python gave the same verdict every time.

## Getting started

To use the demo offline, download the repository and open `web/index.html`. It needs no installation.

To rebuild everything, use Python 3.12 or 3.13. The last check also needs Node.js.

```bash
git clone https://github.com/pardripp/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
sh run_all.sh
```

This takes about an hour on a 4-core CPU and downloads the dataset (17 MB) on the first run. To train a
single model:

```bash
python src/train.py lstm --seed 3
```

Results may shift slightly on a different processor or TensorFlow version.

## Project structure

```
├── notebooks/
│   └── original_rnn.ipynb   The starting point: a simple RNN
├── src/
│   ├── data.py              Loads and encodes the reviews
│   ├── train.py             Trains a neural network
│   ├── baseline.py          Trains the word counter
│   ├── evaluate.py          Selects on validation data, then scores the test set
│   ├── stress_tests.py      Tests negation, sarcasm and long reviews
│   ├── charts.py            Draws the charts
│   ├── export_web.py        Packs the models for the browser
│   └── check_web.py         Checks the browser version against Python
├── web/                     The live demo
├── results/                 Measured results as JSON
├── docs/                    Images for this page
├── index.html               Redirects the website to web/
└── run_all.sh               Runs the full pipeline
```

## Limitations

- It misreads negation and sarcasm, sometimes with high confidence.
- It was trained on full-length movie reviews in English. Very short text and other topics are unreliable.
- Words outside the 10,000 most common ones are ignored in the explanations and treated alike by the models.
- 123 test reviews also appear in the training file. Leaving them out changes the best accuracy from 90.35% to 90.31%.

## Built with

Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib and plain JavaScript, hosted on GitHub Pages.

## Dataset

[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/): Maas et al., *Learning Word
Vectors for Sentiment Analysis*, ACL 2011.

## Author

**Parthip Binu** · [@pardripp](https://github.com/pardripp)

## License

Released under the [MIT License](LICENSE).
