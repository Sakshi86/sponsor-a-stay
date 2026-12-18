"""Build parity cases: Python features + tree-walk probabilities for synthetic pets.

Usage: python3 tests/make_parity.py notebook/sponsor_a_stay.py app/model.json /tmp/cases.json

The rows are made up here, so no competition data is needed or stored.
"""
import re, json, sys, random
import numpy as np

src = open(sys.argv[1]).read()
start = src.index("COLOR_CODE = {"); end = src.index("X = np.array(")
ns = {"re": re}; exec(src[start:end], ns)
model = json.load(open(sys.argv[2]))

rng = random.Random(1)
BREEDS = ["", "Mixed Breed", "Unknown", "Domestic Short Hair", "Domestic Medium Hair", "Domestic Long Hair",
          "Labrador Retriever", "Poodle", "Persian", "Siamese", "Beagle", "Shih Tzu", "Golden Retriever"]
COLORS = ["Black", "Brown", "Golden", "Cream", "Gray", "White", "Yellow"]
PHRASES = ["very friendly and playful", "found as a stray near the market", "vaccinated and dewormed",
           "spayed last month", "toilet trained", "urgent, needs a home asap", "cute little kitten",
           "gentle senior who loves naps", "rescued from the drain", "free to a good home", "adorable puppy",
           "loving and affectionate", "active and energetic", "calm, quiet and shy"]

def synth():
    return {
        "Type": rng.choice(["Dog", "Cat"]),
        "Age": rng.choice([0, 1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 60, 96, 150]),
        "Breed1": rng.choice(BREEDS),
        "Gender": rng.choice(["Male", "Female"]),
        "Color1": rng.choice(COLORS),
        "Color2": rng.choice(COLORS + ["No Color", "No Color", None]),
        "MaturitySize": rng.choice(["Small", "Medium", "Large", "Extra Large"]),
        "FurLength": rng.choice(["Short", "Medium", "Long"]),
        "Vaccinated": rng.choice(["Yes", "No", "Not Sure"]),
        "Sterilized": rng.choice(["Yes", "No", "Not Sure"]),
        "Health": rng.choice(["Healthy", "Healthy", "Minor Injury", "Serious Injury"]),
        "Fee": rng.choice([0, 0, 0, 0, 50, 100, 150, 300, 1000]),
        "Description": " ".join(rng.sample(PHRASES, rng.randint(0, 5))).capitalize() or None,
        "PhotoAmt": rng.choice([0, 1, 2, 3, 4, 5, 8, 12, 20]),
    }

rows = [synth() for _ in range(400)]
rows += [
  {"Type":"Cat","Age":"3","Breed1":"","Gender":"Male","Color1":"Gray","Color2":"","MaturitySize":"Small","FurLength":"Long","Vaccinated":"Yes","Sterilized":"No","Health":"Healthy","Fee":"0","Description":"Found as a stray 🐱 very manja!! FREE to a good home","PhotoAmt":"0"},
  {"Type":"Dog","Age":200,"Breed1":"Domestic Short Hair","Gender":"Female","Color1":"Nope","Color2":None,"MaturitySize":"Extra Large","FurLength":None,"Vaccinated":None,"Sterilized":"Yes","Health":"Serious Injury","Fee":5000,"Description":None,"PhotoAmt":99},
]

def walk(x):
    k = model["num_class"]; raw = np.zeros(k)
    for i, t in enumerate(model["trees"]):
        n = t["root"]
        while n >= 0: n = t["l"][n] if x[t["f"][n]] <= t["t"][n] else t["r"][n]
        raw[i % k] += t["v"][-n-1]
    e = np.exp(raw - raw.max()); return (e / e.sum()).tolist()

out = [{"row": r, "vec": (v := ns["featurize_row"](r)), "probs": walk(v)} for r in rows]
json.dump(out, open(sys.argv[3], "w"), default=str)
print(len(out))
