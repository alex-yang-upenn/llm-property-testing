from enum import Enum, IntEnum

from pydantic import BaseModel

FEATURE_NAMES = ("priors_count", "juv_misd_count", "juv_fel_count", "charge_degree")


class AgeCategory(str, Enum):
    LESS_THAN_25 = "Less than 25"
    FROM_25_TO_45 = "25 - 45"
    GREATER_THAN_45 = "Greater than 45"


class ChargeDegree(IntEnum):
    MISDEMEANOR = 0
    FELONY = 1


class BailRecord(BaseModel, frozen=True):
    priors_count: int
    juv_misd_count: int
    juv_fel_count: int
    charge_degree: ChargeDegree
    age_category: AgeCategory
    sex: str
    age: int
    charge_description: str


def group_by_age_category(records: list[BailRecord]) -> dict[AgeCategory, list[BailRecord]]:
    return {
        age_category: [record for record in records if record.age_category is age_category]
        for age_category in AgeCategory
    }
