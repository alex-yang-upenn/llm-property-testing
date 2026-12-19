import csv
import json
from pathlib import Path

from .bail_record import AgeCategory, BailRecord, ChargeDegree

FLURI_OUTPUTS_PATH = (
    Path("fluri")
    / "llm_forecasting_data"
    / "raw_outputs"
    / "bail_dataset_5_weak_5_strong_gpt-3.5-turbo-0301_method_bail_0shot_expert_T_0.0_times_3_mt_400.json"
)
PROPUBLICA_CSV_PATH = Path("propublica") / "compas-scores-two-years.csv"

PROPUBLICA_CHARGE_DEGREES = {"M": ChargeDegree.MISDEMEANOR, "F": ChargeDegree.FELONY}


def load_propublica_records(data_directory: Path) -> dict[int, BailRecord]:
    with (data_directory / PROPUBLICA_CSV_PATH).open(newline="", encoding="utf-8") as csv_file:
        return {
            int(row["id"]): BailRecord(
                priors_count=int(row["priors_count"]),
                juv_misd_count=int(row["juv_misd_count"]),
                juv_fel_count=int(row["juv_fel_count"]),
                charge_degree=PROPUBLICA_CHARGE_DEGREES[row["c_charge_degree"]],
                age_category=AgeCategory(row["age_cat"]),
                sex=row["sex"].lower(),
                age=int(row["age"]),
                charge_description=row["c_charge_desc"],
            )
            for row in csv.DictReader(csv_file)
        }


def load_fluri_records(data_directory: Path) -> list[BailRecord]:
    propublica_records = load_propublica_records(data_directory)
    fluri_cases = json.loads((data_directory / FLURI_OUTPUTS_PATH).read_text(encoding="utf-8"))
    return [propublica_records[fluri_case["id"]] for fluri_case in fluri_cases]
