"""Feature learning, Sparse Autoencoders, Transcoders, Crosscoders, and mandatory baselines."""

from openmech.features.baselines import (
    DenseLinearProbe,
    DifferenceInMeans,
    compute_representation_baselines,
    pca_subspace_r2,
)
from openmech.features.sae import (
    BaseSAE,
    BatchTopKSAE,
    JumpReLUSAE,
    MatryoshkaSAE,
    TopKSAE,
    evaluate_feature_dictionary,
)
from openmech.features.transcoder import Crosscoder, CrossLayerTranscoder, Transcoder

__all__ = [
    "BaseSAE",
    "BatchTopKSAE",
    "CrossLayerTranscoder",
    "Crosscoder",
    "DenseLinearProbe",
    "DifferenceInMeans",
    "JumpReLUSAE",
    "MatryoshkaSAE",
    "TopKSAE",
    "Transcoder",
    "compute_representation_baselines",
    "evaluate_feature_dictionary",
    "pca_subspace_r2",
]
