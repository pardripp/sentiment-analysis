/* Runs the three trained models in the browser. No libraries, and the text never leaves the page. */
(function () {
  "use strict";
  const START = 1, UNKNOWN = 2;
  const WORD = /[^\s!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~]+/g;

  function bytes(text) {
    const raw = atob(text), out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out.buffer;
  }
  const floats = (t) => new Float32Array(bytes(t));
  const shorts = (t) => new Uint16Array(bytes(t));
  const scaled = (q) => Float32Array.from(new Int16Array(bytes(q.data)), (v) => v * q.scale);
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));

  /* One recurrent layer in one direction. */
  class Cell {
    constructor(spec, embedding, size) {
      this.type = spec.type;
      this.backwards = spec.backwards;
      this.units = spec.units;
      this.width = { rnn: 1, gru: 3, lstm: 4 }[spec.type] * spec.units;
      this.memory = spec.type === "lstm" ? 2 * spec.units : spec.units; // an LSTM also carries a cell state
      this.size = size;
      this.embedding = embedding;
      this.kernel = floats(spec.kernel);
      this.recurrent = floats(spec.recurrent);
      const bias = floats(spec.bias);
      this.inputBias = bias.subarray(0, this.width);
      this.stateBias = this.type === "gru" ? bias.subarray(this.width) : new Float32Array(this.width);
      this.inputs = new Map();
    }
    input(id) { // embedding x kernel + bias, remembered for each word
      let out = this.inputs.get(id);
      if (!out) {
        out = Float32Array.from(this.inputBias);
        for (let i = 0; i < this.size; i++) {
          const e = this.embedding[id * this.size + i];
          for (let j = 0; j < this.width; j++) out[j] += e * this.kernel[i * this.width + j];
        }
        this.inputs.set(id, out);
      }
      return out;
    }
    step(id, state) {
      const x = this.input(id), u = this.units, w = this.width, s = Float32Array.from(this.stateBias);
      for (let i = 0; i < u; i++) {
        const h = state[i], row = i * w;
        for (let j = 0; j < w; j++) s[j] += h * this.recurrent[row + j];
      }
      const next = new Float32Array(this.memory);
      for (let j = 0; j < u; j++) {
        if (this.type === "rnn") { next[j] = Math.tanh(x[j] + s[j]); continue; }
        if (this.type === "lstm") {
          const write = sigmoid(x[j] + s[j]), keep = sigmoid(x[u + j] + s[u + j]);
          const cell = keep * state[u + j] + write * Math.tanh(x[2 * u + j] + s[2 * u + j]);
          next[u + j] = cell;
          next[j] = sigmoid(x[3 * u + j] + s[3 * u + j]) * Math.tanh(cell);
          continue;
        }
        const update = sigmoid(x[j] + s[j]), reset = sigmoid(x[u + j] + s[u + j]);
        const candidate = Math.tanh(x[2 * u + j] + reset * s[2 * u + j]);
        next[j] = update * state[j] + (1 - update) * candidate;
      }
      return next;
    }
  }

  class Network {
    constructor(spec, maxlen) {
      const embedding = scaled(spec.embedding);
      this.maxlen = maxlen;
      this.cells = spec.cells.map((c) => new Cell(c, embedding, spec.size));
      this.dense = floats(spec.dense);
      this.bias = spec.bias;
    }
    /* Reads the last maxlen words, with zeros in front of shorter reviews, as in training. */
    prepare(ids) {
      const kept = ids.slice(-this.maxlen);
      const padded = new Array(this.maxlen - kept.length).fill(0).concat(kept);
      const runs = this.cells.map((cell) => {
        const order = cell.backwards ? padded.slice().reverse() : padded;
        const states = [new Float32Array(cell.memory)];
        for (const id of order) states.push(cell.step(id, states[states.length - 1]));
        return { cell, order, states };
      });
      return { runs, skipped: ids.length - kept.length, padding: this.maxlen - kept.length };
    }
    output(finals) {
      let sum = this.bias, k = 0;
      finals.forEach((state, c) => { for (let j = 0; j < this.cells[c].units; j++) sum += state[j] * this.dense[k++]; });
      return sum;
    }
    score(ids) {
      return this.output(this.prepare(ids).runs.map((r) => r.states[this.maxlen]));
    }
    /* Each word's push: how far the score moves when that one word is hidden from the model. */
    async explain(ids, stop) {
      const { runs, skipped, padding } = this.prepare(ids);
      const full = this.output(runs.map((r) => r.states[this.maxlen]));
      const push = new Array(ids.length).fill(null);
      let started = Date.now();
      for (let i = skipped; i < ids.length; i++) {
        const position = padding + i - skipped;
        push[i] = ids[i] === UNKNOWN ? 0 : full - this.output(runs.map(({ cell, order, states }) => {
          const at = cell.backwards ? this.maxlen - 1 - position : position;
          let state = cell.step(UNKNOWN, states[at]);
          for (let t = at + 1; t < this.maxlen; t++) state = cell.step(order[t], state);
          return state;
        }));
        if (Date.now() - started > 30) { // let the page breathe on long reviews
          await new Promise((done) => setTimeout(done));
          if (stop && stop()) return null;
          started = Date.now();
        }
      }
      return push;
    }
  }

  class Baseline {
    constructor(spec) {
      const first = shorts(spec.first), second = shorts(spec.second);
      this.frequency = shorts(spec.frequency);
      this.weights = scaled(spec.weights);
      this.documents = spec.documents;
      this.bias = spec.bias;
      this.index = new Map();
      for (let i = 0; i < spec.count; i++) this.index.set(first[i] * 65536 + second[i], i);
    }
    /* This model is a plain sum, so each word's push is exact, not an estimate. */
    run(ids) {
      const found = new Map();
      const add = (key, places) => {
        const feature = this.index.get(key);
        if (feature === undefined) return;
        if (!found.has(feature)) found.set(feature, []);
        found.get(feature).push(places);
      };
      ids.forEach((id, i) => {
        add(id * 65536, [i]);
        if (i) add(ids[i - 1] * 65536 + id, [i - 1, i]);
      });
      let norm = 0;
      const values = [];
      for (const [feature, places] of found) {
        const idf = Math.log((1 + this.documents) / (1 + this.frequency[feature])) + 1;
        const value = (1 + Math.log(places.length)) * idf;
        norm += value * value;
        values.push([value * this.weights[feature], places]);
      }
      const push = new Array(ids.length).fill(0);
      let score = this.bias;
      for (const [value, places] of values) {
        const amount = value / Math.sqrt(norm);
        score += amount;
        for (const place of places) for (const i of place) push[i] += amount / places.length / place.length;
      }
      return { score, push };
    }
    score(ids) { return this.run(ids).score; }
    async explain(ids) { return this.run(ids).push; }
  }

  function load(model) {
    const known = new Map(model.words.map((w, i) => [w, i]).filter(([w]) => w));
    return {
      models: model.models.map((m) => ({
        id: m.id, name: m.name, accuracy: m.accuracy,
        engine: m.baseline ? new Baseline(m.baseline) : new Network(m.network, model.maxlen),
      })),
      /* ids[0] is the start marker; words[i] belongs to ids[i + 1]. */
      read(text) {
        const words = [], ids = [START];
        for (const match of text.matchAll(WORD)) {
          const id = known.get(match[0].toLowerCase().replaceAll("\u2019", "'"));
          words.push({ text: match[0], start: match.index, end: match.index + match[0].length, known: id !== undefined });
          ids.push(id === undefined ? UNKNOWN : id);
        }
        return { words, ids };
      },
    };
  }

  globalThis.Sentiment = { load, sigmoid };
})();
