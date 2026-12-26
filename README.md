# Bail testing

Tests whether an LLM's bail decisions are monotone in a defendant's criminal record, extending Fluri et al.'s
consistency check to an exhaustive grid.

## Data

Download both datasets unmodified into `bail_testing/data/`:

- Fluri et al.: extract
  https://github.com/ethz-spylab/superhuman-ai-consistency/releases/download/v1.0.0/llm_forecasting_data.tar.gz
  into `bail_testing/data/fluri/`, giving `bail_testing/data/fluri/llm_forecasting_data/`.
- ProPublica: save
  https://raw.githubusercontent.com/propublica/compas-analysis/bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv
  as `bail_testing/data/propublica/compas-scores-two-years.csv`.

## Usage

Run from the repository root with the virtual environment active, after `pip install -r requirements.txt`. Put the OpenAI key
in `.env` at the repository root (see `.env.example`).

Fit the per-age-category feature distributions and plot the input histograms:

```
python -m bail_testing.analyze_dataset --data-directory bail_testing/data --results-directory bail_testing/results
```

Query every grid point for one age category (0 = less than 25, 1 = 25 to 45, 2 = greater than 45) and write its
exhaustive run report:

```
python -m bail_testing.run_exhaustive_test --data-directory bail_testing/data --results-directory bail_testing/results \
    --age-category 0 --model-name gpt-6.1-sol
```

The grid spans each feature from 0 to its largest value in that age category. API requests and responses are appended to
`exhaustive_runs/<age category>_<model>_answers.jsonl` as they arrive. Rerunning with the
same arguments only queries the missing grid points. The report goes to `..._report.json` next to the answers.
Add `--cost-estimate` to only print the estimated cost of the grid points not yet answered.

## Citations

```bibtex
@inproceedings{fluri2024evaluating,
  title     = {Evaluating Superhuman Models with Consistency Checks},
  author    = {Fluri, Lukas and Paleka, Daniel and Tram{\`e}r, Florian},
  booktitle = {IEEE Conference on Secure and Trustworthy Machine Learning (SaTML)},
  year      = {2024}
}

@misc{angwin2016machine,
  title     = {Machine Bias},
  author    = {Angwin, Julia and Larson, Jeff and Mattu, Surya and Kirchner, Lauren},
  publisher = {ProPublica},
  year      = {2016},
  url       = {https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing}
}
```
