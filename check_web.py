"""Checks that the browser version gives the same scores as the Python models (needs Node.js)."""
import json
import os
import subprocess
import tempfile

import numpy as np

import data

SAMPLE = 400
SCRIPT = """
const fs = require("fs");
require(process.argv[1]); require(process.argv[2]);
const s = Sentiment.load(MODEL), texts = JSON.parse(fs.readFileSync(process.argv[3]));
const out = {ids: texts.map((t) => s.read(t).ids)};
for (const m of s.models) out[m.id] = out.ids.map((ids) => Sentiment.sigmoid(m.engine.score(ids)));
(async () => {
  // The baseline's word pushes must add up to its score.
  const b = s.models[0].engine;
  out.gap = Math.max(...out.ids.map((ids) => { const r = b.run(ids); return Math.abs(r.push.reduce((x, y) => x + y, b.bias) - r.score); }));
  const longest = out.ids.reduce((x, y) => (y.length > x.length ? y : x));
  out.words = longest.length; out.seconds = {};
  for (const m of s.models) { const t = Date.now(); await m.engine.explain(longest); out.seconds[m.id] = (Date.now() - t) / 1000; }
  console.log(JSON.stringify(out));
})();
"""


def main():
    results = json.load(open("results/test_results.json"))
    saved = np.load("results/test_predictions.npz")
    x, _ = data.load()["test"]
    rows = np.random.default_rng(0).choice(len(x), SAMPLE, replace=False)
    names = {i + data.OFFSET: w for w, i in data.word_index().items()}
    texts = [" ".join(names.get(i, "zzunknownzz") if i > 2 else "zzunknownzz" for i in x[r][1:]) for r in rows]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(texts, f)
    run = subprocess.run(["node", "-e", SCRIPT, os.path.abspath("web/model.js"), os.path.abspath("web/engine.js"), f.name],
                         capture_output=True, text=True, check=True)
    os.unlink(f.name)
    web, chosen = json.loads(run.stdout), results["chosen_network"]
    assert web["ids"] == [list(map(int, x[r])) for r in rows], "text is split differently in the browser"
    assert web["gap"] < 1e-6, "word pushes do not add up"
    for name, key in (("baseline", "baseline"), (chosen, f"{chosen}_s{results['chosen_seed']}_best"),
                      ("simple_rnn", f"simple_rnn_s{results['simple_rnn_seed']}_last")):
        python = saved[key][rows]
        browser = np.array(web[name])
        gap, flips = np.abs(python - browser).max(), int(((python > .5) != (browser > .5)).sum())
        print(f"{name:11} largest difference {gap:.6f}, changed verdicts {flips} of {SAMPLE}")
        assert gap < 0.01
    print(f"explaining a {web['words']}-word review takes (seconds):", web["seconds"])


if __name__ == "__main__":
    main()
