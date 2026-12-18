// Walks the exported LightGBM trees (model.json) in plain JavaScript. No runtime, no server.
(function (root) {
  function predictProba(model, x) {
    const k = model.num_class;
    const raw = new Array(k).fill(0);
    const trees = model.trees;
    for (let i = 0; i < trees.length; i++) {
      const t = trees[i];
      let n = t.root;
      while (n >= 0) n = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
      raw[i % k] += t.v[-n - 1];
    }
    const m = Math.max(...raw);
    const e = raw.map((r) => Math.exp(r - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  }

  function expectedMonths(model, probs) {
    return probs.reduce((acc, p, i) => acc + p * model.midpoint_months[i], 0);
  }

  function waitClass(model, probs) {
    const score = probs.reduce((acc, p, i) => acc + p * i, 0);
    let c = 0;
    for (const t of model.thresholds) if (score >= t) c++;
    return c;
  }

  const api = { predictProba, expectedMonths, waitClass };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SASModel = api;
})(typeof self !== "undefined" ? self : this);
