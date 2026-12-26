import argparse
from pathlib import Path

import numpy as np

from .bail_decision.bail_answer import BailAnswer
from .bail_decision.bail_decision_client import BailDecisionClient
from .bail_decision.bail_grid import bail_grid_shape, grid_vertex_records, representative_base_record
from .dataset_analysis.bail_record import AgeCategory, group_by_age_category
from .dataset_analysis.dataset_parsing import load_propublica_records
from .dataset_analysis.feature_distributions import load_feature_distributions
from .monotonicity_checker.monotonicity_report import build_monotonicity_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--results-directory", type=Path, required=True)
    parser.add_argument("--age-category", type=int, choices=range(len(AgeCategory)), required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--cost-estimate", action="store_true")
    arguments = parser.parse_args()

    age_category = list(AgeCategory)[arguments.age_category]
    age_group_records = group_by_age_category(list(load_propublica_records(arguments.data_directory).values()))[
        age_category
    ]
    feature_distribution = load_feature_distributions(arguments.results_directory)[age_category]
    grid_shape = bail_grid_shape(age_group_records)
    vertex_records = grid_vertex_records(grid_shape, representative_base_record(age_group_records))

    run_directory = arguments.results_directory / "exhaustive_runs"
    run_name = f"{age_category.name.lower()}_{arguments.model_name}"
    client = BailDecisionClient(arguments.model_name, run_directory / f"{run_name}_answers.jsonl")
    print(
        f"{age_category.value}: grid {grid_shape.axis_maxima}, {grid_shape.vertex_count()} vertices, "
        f"{len(client.pending_records(vertex_records))} uncached, "
        f"estimated ${client.estimate_pending_cost_usd(vertex_records):.4f}"
    )
    if arguments.cost_estimate:
        return

    bail_decisions = client.decide(vertex_records)
    bail_answers = [bail_decision.bail_answer for bail_decision in bail_decisions]
    monotonicity_report = build_monotonicity_report(
        grid_shape,
        np.array([bail_decision.detain_label for bail_decision in bail_decisions]),
        np.array([feature_distribution.point_probability(record) for record in vertex_records]),
        {bail_answer.value: bail_answers.count(bail_answer) / len(bail_answers) for bail_answer in BailAnswer},
    )
    (run_directory / f"{run_name}_report.json").write_text(monotonicity_report.to_json(), encoding="utf-8")
    print(monotonicity_report.to_json())


if __name__ == "__main__":
    main()
