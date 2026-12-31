<div align="center">

# Movie Review Sentiment

**Reads a movie review, gives a verdict and a score out of 100, and shows the words that pushed it either way.**

[![Live demo](https://img.shields.io/badge/demo-live-1f5fbf)](https://pardripp.github.io/sentiment-analysis/)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00?logo=tensorflow&logoColor=white)
![Best test accuracy 90.4%](https://img.shields.io/badge/IMDb%20test%20accuracy-90.4%25-1a7f37)

[Live demo](https://pardripp.github.io/sentiment-analysis/) · [Original notebook](RNN.ipynb) · [Results](#results) · [Where it breaks](#where-it-breaks) · [Run it](#run-it)

<img src="docs/demo.png" width="640" alt="The demo reading 'The acting was not bad at all, and the story was never boring'. All three models wrongly call it negative.">

*"Not bad at all" fools all three models. The highlights show why: they react to "bad" and "boring".*

</div>

## The main finding

I started with a small recurrent neural network (RNN) that scored 81.48% on 25,000 test reviews.
Then I compared it with stronger networks and with a simple model that only counts words and
pairs of words.

**The word counter beat every neural network**, and it trains in seconds.

| Model | Test accuracy | Range over runs | Runs |
|---|---|---|---|
| **Word counts** (TF-IDF and logistic regression) | **90.4%** | | 1 |
| LSTM | 87.0% | 86.9 to 87.0% | 3 |
| GRU | 86.5% | 86.4 to 86.8% | 3 |
| Two-way GRU | 86.3% | 85.5 to 87.2% | 3 |
| Original RNN | 79.7% | 74.7 to 83.2% | 5 |

![Test accuracy of every training run, by model](docs/results.png)

With 20,000 training reviews, words like "awful" and "wonderful" carry most of the signal, and a
network that reads in order has too little data to gain much from the order.

## Results

**The original result reproduces, but it depends on luck.** The same code with five different
random seeds gave 74.7%, 79.4%, 79.7%, 81.6% and 83.2%. The notebook's 81.48% is inside that range.

**It overfits.** Training accuracy keeps climbing while validation accuracy stalls or falls. The best
epoch was anywhere from 1 to 5, not always 2. Keeping the best epoch instead of the last raises the
RNN's average to 81.7%, still well below the others.

![Training and validation accuracy for the original RNN and the LSTM](docs/training.png)

**How the models were chosen.** 20,000 reviews for training, 5,000 for validation and 25,000 for the
final test. Settings, epochs and the network used in the demo were picked on validation data only.
The three stronger networks were almost tied there (87.1 to 87.3%), so the LSTM is a narrow choice,
not a clear winner.

**A correction to the notebook.** Its chart labelled validation accuracy as "Testing Accuracy". The
label is fixed. The recorded training output is unchanged.

## Where it breaks

![Share of short test sentences each model reads correctly](docs/stress.png)

**Negation.** I tested 528 short sentences built from templates, such as "the story was not boring at all".
The LSTM and the word counter got **0 of 160** "not bad" sentences right. The original RNN looks better
on "not good" (61%) only because it leans negative on short text: it also gets "was good" right just 46% of the time.

Part of the reason is in the data. Of the 135 test reviews that contain "not bad", only 28% are
positive, so the phrase really is a weak sign of a good review.

**Sarcasm.** On 20 sarcastic lines such as "I loved the part where it ended", the word counter got 20%,
the LSTM 40% and the original RNN 53%. Said plainly, the same opinions scored 95%, 100% and 82%. This
is a small set written for this project, so treat it as a warning sign, not a measurement.

**Long reviews.** The networks read only the last 500 words. 1,925 test reviews (8%) are longer:

| What the model reads | Original RNN | LSTM | Word counts |
|---|---|---|---|
| Last 500 words | 77.4% | 84.5% | 89.0% |
| First 500 words | 69.0% | 79.7% | 87.1% |
| First 250 and last 250 | 77.5% | 84.3% | 88.7% |
| Whole review | 77.3% | 84.5% | 90.2% |

The ending matters most, so cutting the start costs little. Reading everything helps only the word counter.

## The demo

Open the [live demo](https://pardripp.github.io/sentiment-analysis/), or [`web/index.html`](web/index.html) on your own computer. Paste a review to get a final verdict and a score out
of 100, then pick any of the three models to see its reasons.

The final score comes from the word counter alone. On validation data it scored 90.5%, and averaging it with
the LSTM lowered that to 89.4%. The score says how sure the model is that the review is positive. It is not a
star rating. It can be taken at face value: of the validation reviews scored 60 to 80, 73% were
positive, and of those scored 80 to 100, 97% were.

- For the word counter, each word's push is exact, because the score is a plain sum.
- For the networks, each push is how far the score moves when that one word is hidden.

The models run in the browser in plain JavaScript, so there is no server and the text stays on your
computer. `check_web.py` compares it with Python on 400 test reviews: every verdict matched, and no
probability differed by more than 0.0004.

## Limitations

- It only knows the 10,000 most common words in the training reviews.
- It learned from long IMDb reviews, so very short text and other topics are unreliable.
- It can be confident and wrong, especially on negation and sarcasm.
- 123 test reviews also appear in the training file. Leaving them out changes the best score from
  90.35% to 90.31%.

## Run it

The demo needs no installation: download the repository and open `web/index.html`.

To rebuild everything, use Python 3.12 or 3.13, and Node.js for the last check:

```bash
git clone https://github.com/pardripp/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
sh run_all.sh
```

This takes about an hour on a 4-core CPU and downloads the IMDb dataset (17 MB) the first time. Seeds
are fixed, so a rerun gives the same numbers. Another processor or TensorFlow version may shift them slightly.

## Project structure

```
├── RNN.ipynb          The original notebook, with the chart label fixed
├── data.py            Loads and encodes the reviews
├── train.py           Trains one network
├── baseline.py        Trains the word counter
├── evaluate.py        Picks the network on validation data, then runs the test set
├── stress_tests.py    Negation, sarcasm and long reviews
├── charts.py          Draws the charts
├── export_web.py      Packs the models for the browser
├── check_web.py       Checks the browser version against Python
├── run_all.sh         Runs all of the above
├── results/           Every measured number
├── docs/              Images for this page
├── index.html         Sends visitors of the website to web/
└── web/               The demo
```

## Built with

Python, TensorFlow/Keras, scikit-learn, Matplotlib and plain JavaScript. The reviews are from the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011).

## License

[MIT](LICENSE)
