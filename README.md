# Sponsor-a-Stay

Entry for Kaggle's **PetFinder.my – AI Fur Good** hackathon. A LightGBM model predicts how long a shelter pet is
likely to wait for a home; the app turns that into a need-sized monthly sponsorship ask and lists the pets
likely to wait longest first. The model runs in the visitor's browser, so hosting is static and inference is free.

## Data
This repo holds no competition data. The model is trained on the
[PetFinder.my Adoption Prediction](https://www.kaggle.com/competitions/petfinder-adoption-prediction) data on Kaggle;
add that competition as an input to the notebook there. Off Kaggle the notebook downloads TensorFlow's public
`petfinder-mini` sample at run time. The parity cases in `notebook/output/parity_cases.json` are made-up pets.

The shipped `model.json` and the metrics in `summary.json` come from the full run in the public Kaggle notebook,
[Sponsor-a-Stay](https://www.kaggle.com/code/sakshikaggle/sponsor-a-stay): 11,565 single-pet listings, five folds
grouped by rescuer, 425 trees. Tuned QWK is 0.368 for LightGBM against 0.279 for logistic regression.
The copy of the notebook here has its outputs cleared; the Kaggle page shows the full-data outputs.

## Folders
- `notebook/sponsor_a_stay.ipynb` – the public Kaggle notebook (train, validate, error analysis, export, simulation, cost sheet).
  `sponsor_a_stay.py` is the same code as a script. On Kaggle it finds the competition's Adoption Prediction `train.csv`
  under `/kaggle/input` and validates with GroupKFold by RescuerID; elsewhere it falls back to TensorFlow's public `petfinder-mini` sample.
- `notebook/output/` – `model.json` (exported trees), `summary.json` (metrics), `parity_cases.json` (made-up pets for the parity test).
- `app/` – the static web app: `index.html`, `app.js`, `features.js` (mirrors the notebook's features), `model.js` (tree walker),
  `pets.js` (made-up demo pets and the editable RM cost table), `model.json`.
- `tests/` – parity check that the browser features and predictions match Python exactly.

## Run the parity test
    python3 tests/make_parity.py notebook/sponsor_a_stay.py app/model.json /tmp/cases.json
    node tests/parity.test.js "$PWD/app" /tmp/cases.json

## Run the app locally
    npx http-server app -p 8080     # then open http://localhost:8080

## Deploy
Any static host works (Vercel, GitHub Pages, Cloudflare Pages): publish the `app/` folder as is. No build step.

## After retraining on Kaggle
Copy `/kaggle/working/model.json` over `app/model.json`, then run the parity test:
    python3 tests/make_parity.py notebook/sponsor_a_stay.py app/model.json /tmp/cases.json
    node tests/parity.test.js "$PWD/app" /tmp/cases.json

## Licence
The code is released under the [MIT License](LICENSE).
