// Mirrors featurize_row() in the Kaggle notebook exactly. Keep the two in step.
(function (root) {
  const COLOR_CODE = { Black: 0, Brown: 1, Golden: 2, Cream: 3, Gray: 4, White: 5, Yellow: 6, "No Color": 7 };
  const SIZE_CODE = { Small: 1, Medium: 2, Large: 3, "Extra Large": 4 };
  const FUR_CODE = { Short: 1, Medium: 2, Long: 3 };
  const YNU_CODE = { Yes: 1, No: 2, "Not Sure": 3 };
  const HEALTH_CODE = { Healthy: 1, "Minor Injury": 2, "Serious Injury": 3 };
  const KEYWORDS = [
    ["kw_vaccinated", /vaccin/],
    ["kw_dewormed", /deworm/],
    ["kw_neutered", /neuter|spay|steril/],
    ["kw_trained", /train/],
    ["kw_playful", /playful|active|energetic/],
    ["kw_friendly", /friendly|loving|affectionate|manja|gentle/],
    ["kw_urgent", /urgent|asap|immediately/],
    ["kw_puppy_kitten", /pupp|kitten/],
    ["kw_free", /\bfree\b/],
    ["kw_rescued", /rescu|found|stray|abandon/],
    ["kw_cute", /cute|adorable|beautiful/],
    ["kw_senior", /\bold\b|senior|elderly/],
  ];
  const num = (v) => { const n = Number(v); return Number.isFinite(n) ? n : 0; };
  const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
  const pick = (map, key, dflt) => (Object.prototype.hasOwnProperty.call(map, key) ? map[key] : dflt);

  function featurize(p) {
    const breed = String(p.Breed1 || "").trim();
    const desc = String(p.Description || "");
    const low = desc.toLowerCase();
    const fee = num(p.Fee);
    const f = {
      is_dog: p.Type === "Dog" ? 1 : 0,
      age_months: clip(num(p.Age), 0, 120),
      breed_pure: (breed === "" || breed === "Mixed Breed" || breed === "Unknown" || breed.startsWith("Domestic")) ? 0 : 1,
      breed_domestic: breed.startsWith("Domestic") ? 1 : 0,
      is_female: p.Gender === "Female" ? 1 : 0,
      color1: pick(COLOR_CODE, p.Color1, 0),
      color2: pick(COLOR_CODE, p.Color2, 7),
      has_color2: (p.Color2 == null || p.Color2 === "" || p.Color2 === "No Color") ? 0 : 1,
      size: pick(SIZE_CODE, p.MaturitySize, 2),
      fur: pick(FUR_CODE, p.FurLength, 1),
      vaccinated: pick(YNU_CODE, p.Vaccinated, 3),
      sterilized: pick(YNU_CODE, p.Sterilized, 3),
      health: pick(HEALTH_CODE, p.Health, 1),
      fee: clip(fee, 0, 3000),
      is_free: fee === 0 ? 1 : 0,
      photo_count: clip(num(p.PhotoAmt), 0, 30),
      desc_chars: Math.min([...desc].length, 5000),
      desc_words: Math.min(desc.split(/\s+/).filter(Boolean).length, 1000),
    };
    for (const [k, re] of KEYWORDS) f[k] = re.test(low) ? 1 : 0;
    return f;
  }

  function toVector(f, featureOrder) { return featureOrder.map((k) => f[k]); }

  const api = { featurize, toVector };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.SASFeatures = api;
})(typeof self !== "undefined" ? self : this);
