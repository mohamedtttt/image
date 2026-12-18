# License plate localisation: Morphology and Evaluation work package
Dataset: https://datasetninja.com/car-license-plate (check LICENSE.md in the download)

    pip install -r requirements.txt
    python tests/check_numpy.py
    python src/evaluate.py tune   --data PATH_TO_DATASET --author YOUR_NAME
    python src/evaluate.py report --data PATH_TO_DATASET --split dev
    python src/run_pipeline.py IMAGE --out result.png
    python app/app.py

`PATH_TO_DATASET` is the folder containing `ds/`.

## Integration
`src/standin.py` is temporary and replaces teammates' loading, split, metric and
segmentation code. Swap in the team's functions, keep the team's `data/split.csv`
if it exists, then run `tune` and `report` again.

Run `report --split test` only once, after the team freezes the final pipeline.
