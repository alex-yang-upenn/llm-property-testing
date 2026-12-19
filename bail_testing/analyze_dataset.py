import argparse
from pathlib import Path

from .dataset_analysis.bail_record import group_by_age_category
from .dataset_analysis.dataset_parsing import load_fluri_records, load_propublica_records
from .dataset_analysis.feature_distributions import write_feature_distributions
from .dataset_analysis.input_histograms import plot_feature_histograms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--results-directory", type=Path, required=True)
    arguments = parser.parse_args()

    propublica_records_by_age = group_by_age_category(list(load_propublica_records(arguments.data_directory).values()))
    fluri_records_by_age = group_by_age_category(load_fluri_records(arguments.data_directory))
    for age_category, propublica_records in propublica_records_by_age.items():
        plot_feature_histograms(
            {"ProPublica": propublica_records, "Fluri": fluri_records_by_age[age_category]},
            arguments.results_directory / "input_statistics" / f"histograms_{age_category.name.lower()}.png",
        )
    write_feature_distributions(propublica_records_by_age, arguments.results_directory)


if __name__ == "__main__":
    main()
