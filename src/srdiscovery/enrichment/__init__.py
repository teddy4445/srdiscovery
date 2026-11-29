"""Physics-guided generative data enrichment (CPU version of a latent-diffusion + physics-correction pipeline, after PhysLDM).

Staged pipeline, every stage fitted on the generator-library runs only:

1. ``FrameRetention`` - seeded choice of N measured frames per sequence.
2. ``PCALatent`` - linear frame encoder/decoder with train-only latent normalisation
   (a CPU stand-in for a learned 3-D VAE).
3. ``LatentDenoiser`` - conditional MLP denoiser with EDM preconditioning and a
   log-uniform sigma schedule (sigma_min 0.02, sigma_max 10), trained with autograd.
4. ``heun_sample`` - deterministic EDM Heun sampler.
5. ``PhysicsResidualCorrector`` - projects generated frames toward the heat-equation
   residual manifold while keeping measured frames bit-identical.

Arms: ``real_only``, ``interpolation``, ``generative``, ``generative_physics``, ``generative_only``,
``generative_physics_only``.
"""

from .pipeline import (
    ARMS,
    EnrichmentPipeline,
    FrameRetention,
    LatentDenoiser,
    PCALatent,
    PhysicsResidualCorrector,
    edm_sigmas,
    enrich,
    heun_sample,
    laplacian_2d,
)

__all__ = [
    "ARMS", "EnrichmentPipeline", "FrameRetention", "LatentDenoiser", "PCALatent",
    "PhysicsResidualCorrector", "edm_sigmas", "enrich", "heun_sample", "laplacian_2d",
]
