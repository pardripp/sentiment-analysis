"""Finds where the models break: negation, sarcasm, and reviews longer than 500 words."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import joblib
import numpy as np
import tensorflow as tf

import data
from baseline import as_text

POSITIVE = ["good", "great", "funny", "interesting", "entertaining", "enjoyable"]
NEGATIVE = ["bad", "boring", "dull", "disappointing", "annoying"]
SUBJECTS = ["the movie", "this film", "the acting", "the story"]
PLAIN = ["{s} was {a}", "{s} was {a} from start to finish"]
NEGATED = ["{s} was not {a}", "{s} wasn't {a}", "{s} was not {a} at all", "{s} was never {a}"]
LEAD_INS = ["", "i watched this with my brother last night. "]

# (sarcastic, the same opinion said plainly). All are negative. Written for this project.
SARCASM = [
    ("Oh great, another two hours of my life I will never get back.", "This was two hours of my life wasted."),
    ("Wow, what a masterpiece. I only fell asleep twice.", "This was so boring that I fell asleep twice."),
    ("Brilliant idea to spend millions on effects and nothing on a script.", "They spent millions on effects and the script is terrible."),
    ("I loved the part where it ended.", "I hated it and was relieved when it ended."),
    ("If you enjoy watching paint dry, this is the perfect film for you.", "This film is as dull as watching paint dry."),
    ("A truly amazing achievement: not one likeable character in the whole movie.", "There is not one likeable character in this awful movie."),
    ("The best part was the popcorn.", "The movie was bad and nothing in it was worth watching."),
    ("Congratulations to the director for making explosions boring.", "The director made even the explosions boring."),
    ("Such wonderful acting, I have seen more emotion from a parking meter.", "The acting was wooden and had no emotion."),
    ("Absolutely stunning how they managed to get every single thing wrong.", "They got every single thing wrong."),
    ("What a fantastic way to ruin a classic book.", "This ruined a classic book."),
    ("I was on the edge of my seat, ready to leave.", "I wanted to leave the whole time because it was so bad."),
    ("Five stars for the exit sign, which gave the finest performance of the night.", "The performances were terrible and I wanted to leave."),
    ("Great film if you hate films.", "This is a horrible film."),
    ("The plot was so clever that even the writers clearly forgot what it was.", "The plot makes no sense and the writing is poor."),
    ("My favourite scene was the credits.", "There was no scene I liked in this mess."),
    ("Superb, I have finally found a cure for insomnia.", "It was so tedious that it put me to sleep."),
    ("Truly unforgettable, no matter how hard I try.", "I wish I could forget this dreadful film."),
    ("Genius casting, the tree in the background acts better than the lead.", "The lead actor is awful and badly cast."),
    ("A delightful comedy, except for the small detail that nothing is funny.", "This comedy is not funny and the jokes are lame."),
]


class Scorer:
    """Gives probabilities for lists of word ids, averaged accuracy coming from several runs."""

    def __init__(self, results):
        chosen, runs = results["chosen_network"], results["networks"]
        load = tf.keras.models.load_model
        self.models = {
            "simple_rnn": [load(f"models/simple_rnn_s{s}_last.keras") for s in runs["simple_rnn"]],
            chosen: [load(f"models/{chosen}_s{s}_best.keras") for s in runs[chosen]],
            "baseline": [joblib.load("models/baseline.joblib")],
        }

    def probabilities(self, name, reviews, maxlen=data.MAXLEN):
        for model in self.models[name]:
            if name == "baseline":
                yield model.predict_proba(as_text(reviews))[:, 1]
            else:
                yield model.predict(data.pad(reviews, maxlen), batch_size=128, verbose=0)[:, 0]

    def accuracy(self, name, reviews, labels, maxlen=data.MAXLEN):
        return float(np.mean([data.accuracy(p, labels) for p in self.probabilities(name, reviews, maxlen)]))


def negation_cases():
    groups = {}
    for title, frames, adjectives, label in (
            ("plain positive (was good)", PLAIN, POSITIVE, 1), ("plain negative (was bad)", PLAIN, NEGATIVE, 0),
            ("negated positive (was not good)", NEGATED, POSITIVE, 0),
            ("negated negative (was not bad)", NEGATED, NEGATIVE, 1)):
        texts = [lead + f.format(s=s, a=a) for lead in LEAD_INS for f in frames for s in SUBJECTS for a in adjectives]
        groups[title] = (texts, [label] * len(texts))
    return groups


def cut(review, how):
    if how == "last 500":
        return review[-500:]
    if how == "first 500":
        return review[:500]
    if how == "first 250 + last 250":
        return review if len(review) <= 500 else review[:250] + review[-250:]
    return review


def main():
    scorer = Scorer(json.load(open("results/test_results.json")))
    sets, out = data.load(), {"negation": {}, "negation_in_real_reviews": {}, "sarcasm": {}, "long_reviews": {}}

    for title, (texts, labels) in negation_cases().items():
        reviews = [data.encode(t) for t in texts]
        out["negation"][title] = {"sentences": len(texts), **{m: scorer.accuracy(m, reviews, labels) for m in scorer.models}}

    x, y = sets["test"]
    index = data.word_index()
    for phrase in ("not good", "not bad"):
        pair = tuple(index[w] + data.OFFSET for w in phrase.split())
        rows = [i for i, r in enumerate(x) if pair in zip(r, r[1:])]
        out["negation_in_real_reviews"][phrase] = {
            "reviews": len(rows), "actually_positive": float(np.mean(y[rows])),
            **{m: scorer.accuracy(m, [x[i] for i in rows], y[rows]) for m in scorer.models}}

    for title, column in (("sarcastic", 0), ("said plainly", 1)):
        reviews = [data.encode(pair[column]) for pair in SARCASM]
        out["sarcasm"][title] = {"sentences": len(reviews), **{m: scorer.accuracy(m, reviews, [0] * len(reviews)) for m in scorer.models}}

    for part in ("val", "test"):
        x, y = sets[part]
        rows = [i for i, r in enumerate(x) if len(r) > 500]
        table = {"reviews": len(rows)}
        for how in ("last 500", "first 500", "first 250 + last 250", "whole review"):
            reviews = [cut(x[i], how) for i in rows]
            table[how] = {m: scorer.accuracy(m, reviews, y[rows], max(map(len, reviews))) for m in scorer.models}
        out["long_reviews"][part] = table
    json.dump(out, open("results/stress_tests.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
