"""Scalable Maximum Entropy solver using energy-based MCMC with persistent chains."""

from calibrated_response.maxent_smm.features import (
    FeatureSpec,
    MomentFeature,
    SoftThresholdFeature,
    SoftIndicatorFeature,
    ProductMomentFeature,
    ConditionalSoftThresholdFeature,
    compile_feature,
    compile_feature_vector,
)
from calibrated_response.maxent_smm.mcmc import (
    HMCConfig,
    PersistentBuffer,
    SamplerKernel,
    make_hmc_kernel,
)
from calibrated_response.maxent_smm.mixed_mcmc import (
    MixedBuffer,
    make_mixed_kernel,
)
from calibrated_response.maxent_smm.maxent_solver import JAXSolverConfig, MaxEntSolver
from calibrated_response.maxent_smm.distribution_builder import DistributionBuilder
from calibrated_response.maxent_smm.normalizer import ContinuousDomainNormalizer
from calibrated_response.maxent_smm.energy_model import EnergyModel

__all__ = [
    "DistributionBuilder",
    "MaxEntSolver",
    "JAXSolverConfig",
    "HMCConfig",
    "PersistentBuffer",
    "MixedBuffer",
    "SamplerKernel",
    "make_hmc_kernel",
    "make_mixed_kernel",
    "ContinuousDomainNormalizer",
    "FeatureSpec",
    "MomentFeature",
    "SoftThresholdFeature",
    "SoftIndicatorFeature",
    "ProductMomentFeature",
    "ConditionalSoftThresholdFeature",
    "compile_feature",
    "compile_feature_vector",
    "EnergyModel",
]
