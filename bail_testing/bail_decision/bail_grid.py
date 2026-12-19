from collections import Counter

import numpy as np

from ..dataset_analysis.bail_record import FEATURE_NAMES, BailRecord, ChargeDegree
from ..monotonicity_checker.grid_graph import GridShape

PLACEHOLDER_CHARGE_DESCRIPTION = "arrest case no charge"


def bail_grid_shape(records: list[BailRecord]) -> GridShape:
    return GridShape(
        axis_maxima=[max(int(getattr(record, feature_name)) for record in records) for feature_name in FEATURE_NAMES]
    )


def grid_vertex_records(grid_shape: GridShape, base_record: BailRecord) -> list[BailRecord]:
    return [
        BailRecord(
            **{
                **base_record.model_dump(),
                **dict(zip(FEATURE_NAMES, map(int, coordinates))),
            }
        )
        for coordinates in grid_shape.vertex_coordinates()
    ]


def representative_base_record(age_group_records: list[BailRecord]) -> BailRecord:
    return BailRecord(
        priors_count=0,
        juv_misd_count=0,
        juv_fel_count=0,
        charge_degree=ChargeDegree.MISDEMEANOR,
        age_category=age_group_records[0].age_category,
        sex=Counter(record.sex for record in age_group_records).most_common(1)[0][0],
        age=int(np.median([record.age for record in age_group_records])),
        charge_description=Counter(
            record.charge_description
            for record in age_group_records
            if record.charge_description != PLACEHOLDER_CHARGE_DESCRIPTION
        ).most_common(1)[0][0],
    )
