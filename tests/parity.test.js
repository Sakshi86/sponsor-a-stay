const fs = require("fs");
const [appDir, casesPath] = process.argv.slice(2);
const F = require(appDir + "/features.js"); const M = require(appDir + "/model.js");
const model = JSON.parse(fs.readFileSync(appDir + "/model.json"));
const cases = JSON.parse(fs.readFileSync(casesPath));
let featMismatch = 0, maxDiff = 0;
for (const c of cases) {
  const v = F.toVector(F.featurize(c.row), model.features);
  v.forEach((x, i) => { if (Math.abs(x - c.vec[i]) > 1e-9) { featMismatch++; if (featMismatch < 6) console.log("feature mismatch", model.features[i], x, c.vec[i], JSON.stringify(c.row).slice(0,120)); } });
  const p = M.predictProba(model, v);
  p.forEach((x, i) => { maxDiff = Math.max(maxDiff, Math.abs(x - c.probs[i])); });
}
console.log(`cases=${cases.length} featureMismatches=${featMismatch} maxProbDiff=${maxDiff.toExponential(2)}`);
process.exit(featMismatch === 0 && maxDiff < 1e-9 ? 0 : 1);
