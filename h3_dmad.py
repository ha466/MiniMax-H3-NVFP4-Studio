"""DMAD's H3 re-noise sampler, scoped to one request under the caller's model lock.

The published student uses four model evaluations, video/audio shifts 12/2, and fresh noise between evaluations.
Its data-ward velocity has the H3 plus sign. Reference equations and schedule:
https://github.com/Yzmblog/DMAD/blob/9a9f664eb03331eb5840aeb314257c0ea1561a96/dmad_h3/sampling.py

Only schedulers are temporarily replaced: the existing pipeline still prepares the packed rows, preserves
conditioning anchors, runs the same transformer/AoTI blocks, and decodes with the same VAEs.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler, MiniMaxH3SchedulerOutput


class DMADScheduler(MiniMaxH3Scheduler):
    """H3 velocity-to-clean prediction followed by re-noising at the next shifted sigma."""

    def __init__(self, shift: float = 12.0):
        super().__init__(shift=shift)
        # Bound by dmad_sampling, shared with initial noise preparation and the other modality.
        # A generator is runtime state and must not be serialized into the scheduler's config.
        self.generator: torch.Generator | None = None

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None):
        if sigmas is None:
            if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int) or num_inference_steps < 1:
                raise ValueError("DMAD requires a positive integer number of model evaluations")
            # H3's base scheduler counts grid points including terminal zero; DMAD counts model evaluations.
            num_inference_steps += 1
        super().set_timesteps(num_inference_steps=num_inference_steps, device=device, sigmas=sigmas)

    @torch.no_grad()
    def step(self, model_output, timestep, sample, return_dict=True):
        if self.timesteps is None or self.sigmas is None:
            raise RuntimeError("Call DMADScheduler.set_timesteps before stepping")
        if self.generator is None or self.generator.device.type != "cpu":
            raise ValueError("DMAD sampling requires the request's CPU generator")
        if isinstance(timestep, int) or (isinstance(timestep, torch.Tensor) and not timestep.is_floating_point()):
            raise ValueError("Pass a scheduler timestep, not an integer step index")
        if self._step_index is None:
            self._step_index = self.index_for_timestep(timestep) if self._begin_index is None else self._begin_index
        if not 0 <= self._step_index < len(self.timesteps):
            raise ValueError("DMAD schedule is exhausted or its begin index is invalid")

        # Use the original sigma grid, not a rounded round trip through t = 1 - sigma.
        sigma = self.sigmas[self._step_index].to(device=sample.device, dtype=torch.float32)
        denoised = sample.float() + sigma * model_output.float()
        if self._step_index == len(self.timesteps) - 1:
            # The final sigma is zero: return x0 without drawing noise that would be multiplied by zero.
            prev_sample = denoised
        else:
            sigma_next = self.sigmas[self._step_index + 1].to(device=sample.device, dtype=torch.float32)
            noise = torch.randn(sample.shape, generator=self.generator, device="cpu", dtype=torch.float32)
            noise = noise.to(device=sample.device)
            prev_sample = (1.0 - sigma_next) * denoised + sigma_next * noise
        self._step_index += 1
        if not return_dict:
            return (prev_sample,)
        return MiniMaxH3SchedulerOutput(prev_sample=prev_sample)


@contextmanager
def dmad_sampling(pipe, generator):
    """Temporarily select DMAD for one pipeline, restoring both original instances even on failure.

    The caller holds _MODEL_LOCK for this entire context. Basic and reference pipelines normally share their
    Euler schedulers; replacing only the selected pipeline keeps those original instances and their shifts intact.
    The existing H3 loop updates generated video rows first, then generated audio rows, so sharing the request's
    CPU generator reproduces DMAD's noise order and never modifies keyframe/reference anchor rows.
    """
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("DMAD sampling requires the request's CPU generator")
    originals = {name: getattr(pipe, name) for name in ("scheduler", "audio_scheduler")}
    schedulers = {"scheduler": DMADScheduler(shift=12.0), "audio_scheduler": DMADScheduler(shift=2.0)}
    for scheduler in schedulers.values():
        scheduler.generator = generator
    try:
        # update_components can fail after replacing one component, so installation belongs inside the try too.
        pipe.update_components(**schedulers)
        yield
    finally:
        pipe.update_components(**originals)
        for scheduler in schedulers.values():
            scheduler.generator = None
