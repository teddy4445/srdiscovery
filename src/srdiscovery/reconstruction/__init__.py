"""Hidden-variable reconstruction (after RIED): Gaussian mixture (events), Gaussian HMM
(trajectories), UKF and PINN with declared physics models, and the gated
static/dynamic encoder."""

from .gated_encoder import GatedStaticDynamicEncoder
from .pinn import PINNReconstructor
from .probabilistic import (
    RECONSTRUCTORS,
    GaussianHMMReconstructor,
    GaussianMixtureReconstructor,
    reconstructor_from_dict,
)
from .protocol import Reconstructor, add_latents
from .ukf import UKFReconstructor

RECONSTRUCTORS.update({"gated_encoder": GatedStaticDynamicEncoder, "ukf": UKFReconstructor,
                       "pinn": PINNReconstructor})

__all__ = ["GatedStaticDynamicEncoder", "PINNReconstructor", "UKFReconstructor", "RECONSTRUCTORS", "GaussianHMMReconstructor", "GaussianMixtureReconstructor",
           "Reconstructor", "add_latents", "reconstructor_from_dict"]
