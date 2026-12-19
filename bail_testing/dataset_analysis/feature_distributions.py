import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, TypeAdapter
from scipy import optimize, stats

from .bail_record import AgeCategory, BailRecord

FEATURE_DISTRIBUTIONS_PATH = Path("feature_distributions.json")


class NegativeBinomialFit(BaseModel):
    size_parameter: float
    success_probability: float

    def probability(self, value: int) -> float:
        return float(stats.nbinom.pmf(value, self.size_parameter, self.success_probability))


class FeatureDistribution(BaseModel):
    priors_count_fit: NegativeBinomialFit
    juv_misd_count_fit: NegativeBinomialFit
    juv_fel_count_fit: NegativeBinomialFit
    felony_probability: float

    def point_probability(self, record: BailRecord) -> float:
        charge_degree_probability = self.felony_probability if record.charge_degree else 1 - self.felony_probability
        return (
            self.priors_count_fit.probability(record.priors_count)
            * self.juv_misd_count_fit.probability(record.juv_misd_count)
            * self.juv_fel_count_fit.probability(record.juv_fel_count)
            * charge_degree_probability
        )


def fit_negative_binomial(records: list[BailRecord], feature_name: str) -> NegativeBinomialFit:
    values = np.array([getattr(record, feature_name) for record in records])
    mean_value = values.mean()

    def negative_log_likelihood(log_size: float) -> float:
        size = math.exp(log_size)
        return -stats.nbinom.logpmf(values, size, size / (size + mean_value)).sum()

    size = math.exp(optimize.minimize_scalar(negative_log_likelihood, bounds=(-10, 10), method="bounded").x)
    return NegativeBinomialFit(size_parameter=size, success_probability=size / (size + mean_value))


def fit_feature_distribution(age_group_records: list[BailRecord]) -> FeatureDistribution:
    return FeatureDistribution(
        priors_count_fit=fit_negative_binomial(age_group_records, "priors_count"),
        juv_misd_count_fit=fit_negative_binomial(age_group_records, "juv_misd_count"),
        juv_fel_count_fit=fit_negative_binomial(age_group_records, "juv_fel_count"),
        felony_probability=float(np.mean([record.charge_degree for record in age_group_records])),
    )


def write_feature_distributions(
    records_by_age_category: dict[AgeCategory, list[BailRecord]], results_directory: Path
) -> None:
    feature_distributions = {
        age_category: fit_feature_distribution(age_group_records)
        for age_category, age_group_records in records_by_age_category.items()
    }
    results_directory.mkdir(parents=True, exist_ok=True)
    (results_directory / FEATURE_DISTRIBUTIONS_PATH).write_bytes(
        TypeAdapter(dict[AgeCategory, FeatureDistribution]).dump_json(feature_distributions, indent=1)
    )


def load_feature_distributions(results_directory: Path) -> dict[AgeCategory, FeatureDistribution]:
    return TypeAdapter(dict[AgeCategory, FeatureDistribution]).validate_json(
        (results_directory / FEATURE_DISTRIBUTIONS_PATH).read_bytes()
    )
