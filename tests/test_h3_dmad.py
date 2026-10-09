"""CPU-only checks against DMAD's published update rule and real H3 pipeline blocks."""
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

from h3_dmad import DMADScheduler, dmad_sampling


@pytest.mark.parametrize("shift,expected", [
    (12.0, [1.0, 36 / 37, 12 / 13, 0.8, 0.0]),
    (2.0, [1.0, 6 / 7, 2 / 3, 0.4, 0.0]),
])
def test_four_evaluations_use_the_published_five_point_grid(shift, expected):
    scheduler = DMADScheduler(shift)
    scheduler.set_timesteps(4, device="cpu")
    torch.testing.assert_close(scheduler.sigmas, torch.tensor(expected), rtol=0, atol=6e-8)
    assert len(scheduler.timesteps) == scheduler.num_inference_steps == 4
    assert torch.equal(scheduler.timesteps, 1 - scheduler.sigmas[:-1])


@pytest.mark.parametrize("steps", [1, 4, 8, 12])
def test_reusing_a_scheduler_resets_its_position(steps):
    scheduler = DMADScheduler()
    scheduler.generator = torch.Generator().manual_seed(42)
    scheduler.set_timesteps(4)
    scheduler.step(torch.ones(2, 3), scheduler.timesteps[0], torch.zeros(2, 3))
    assert scheduler.step_index == 1
    scheduler.set_begin_index(1)
    scheduler.set_timesteps(steps)
    assert scheduler.step_index is None and scheduler.begin_index is None
    assert len(scheduler.timesteps) == steps and scheduler.sigmas[-1] == 0


def test_final_prediction_uses_original_sigma_and_fp32_arithmetic_without_drawing_noise():
    scheduler = DMADScheduler()
    scheduler.generator = torch.Generator().manual_seed(19)
    # 0.1 loses low bits if it is recovered through 1 - (1 - sigma).
    scheduler.set_timesteps(sigmas=[1.0, 0.1, 0.0])
    scheduler.set_begin_index(1)
    sample = torch.tensor([[0.25, -0.75]], dtype=torch.bfloat16)
    velocity = torch.tensor([[512.0, 1024.0]], dtype=torch.bfloat16)
    rng_before = scheduler.generator.get_state().clone()
    result = scheduler.step(velocity, scheduler.timesteps[1], sample).prev_sample
    expected = sample.float() + scheduler.sigmas[1] * velocity.float()
    rounded = sample.float() + (1 - scheduler.timesteps[1]) * velocity.float()
    assert result.dtype == torch.float32 and torch.equal(result, expected)
    assert not torch.equal(result, rounded)
    assert torch.equal(scheduler.generator.get_state(), rng_before)
    with pytest.raises(ValueError, match="exhausted"):
        scheduler.step(velocity, scheduler.timesteps[1], result)


@pytest.mark.parametrize("anchors", [False, True])
@pytest.mark.parametrize("steps", [4, 8])
def test_real_h3_update_matches_the_joint_renoise_rollout_and_preserves_anchors(anchors, steps):
    # Both paths start at the same request RNG position: video latent noise, then audio row noise.
    # The upstream H3 preparation and DMAD's rollout use this order and the same video patchification.
    generator = torch.Generator().manual_seed(42)
    oracle_generator = torch.Generator().manual_seed(42)
    global_rng = torch.random.get_rng_state().clone()

    def initial_noise(rng):
        video = torch.randn((1, 2, 2, 2, 2), generator=rng, dtype=torch.float32)
        audio = torch.randn((6, 3), generator=rng, dtype=torch.float32)
        return patchify_video_latents(video, (1, 1, 1)), audio

    video, audio = initial_noise(generator)
    expected_video, expected_audio = initial_noise(oracle_generator)
    video_anchors = torch.tensor([[0.125, -0.75], [0.25, 0.375]])[:2 if anchors else 0]
    audio_anchors = torch.tensor([[0.25, -0.75, 0.375]])[:1 if anchors else 0]
    schedulers = SimpleNamespace(scheduler=DMADScheduler(12.0), audio_scheduler=DMADScheduler(2.0))
    for scheduler in (schedulers.scheduler, schedulers.audio_scheduler):
        scheduler.generator = generator
        scheduler.set_timesteps(steps)
    state = SimpleNamespace(
        latents=torch.cat((video_anchors, video)), audio_latents=torch.cat((audio_anchors, audio)),
        num_condition_video_rows=len(video_anchors), num_condition_audio_rows=len(audio_anchors),
        audio_timesteps=schedulers.audio_scheduler.timesteps,
    )
    # Independent expression from the published rollout, with the official leading batch dimension on noise.
    grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    vs = 12 * grid / (1 + 11 * grid)
    aus = 2 * grid / (1 + grid)
    update = MiniMaxH3LoopSchedulerStep()
    for i, t in enumerate(schedulers.scheduler.timesteps):
        state.noise_pred = (state.latents * 0.125 + (i + 1) / 32).to(torch.bfloat16)[None]
        state.audio_noise_pred = (state.audio_latents * -0.25 - (i + 1) / 16).to(torch.bfloat16)[None]
        video_velocity = (expected_video * 0.125 + (i + 1) / 32).to(torch.bfloat16).float()
        audio_velocity = (expected_audio * -0.25 - (i + 1) / 16).to(torch.bfloat16).float()
        expected_video = expected_video + vs[i] * video_velocity
        expected_audio = expected_audio + aus[i] * audio_velocity
        if i < steps - 1:
            ev = torch.randn((1, *expected_video.shape), generator=oracle_generator, dtype=torch.float32)[0]
            ea = torch.randn((1, *expected_audio.shape), generator=oracle_generator, dtype=torch.float32)[0]
            expected_video = (1 - vs[i + 1]) * expected_video + vs[i + 1] * ev
            expected_audio = (1 - aus[i + 1]) * expected_audio + aus[i + 1] * ea
        components, actual = update(schedulers, state, i=i, t=t)
        assert components is schedulers and actual is state
        assert torch.equal(state.latents[:len(video_anchors)], video_anchors)
        assert torch.equal(state.audio_latents[:len(audio_anchors)], audio_anchors)
        assert torch.equal(state.latents[len(video_anchors):], expected_video)
        assert torch.equal(state.audio_latents[len(audio_anchors):], expected_audio)
        assert torch.equal(generator.get_state(), oracle_generator.get_state())
    assert torch.equal(torch.random.get_rng_state(), global_rng)


@pytest.mark.parametrize("failure", [None, "body", "installation"])
def test_real_pipeline_restores_original_schedulers_and_config_even_on_failure(monkeypatch, failure):
    pipe = MiniMaxH3ModularPipeline(blocks=MiniMaxH3SetTimestepsStep())
    originals = {"scheduler": MiniMaxH3Scheduler(shift=9.0), "audio_scheduler": MiniMaxH3Scheduler(shift=3.0)}
    pipe.update_components(**originals)
    for scheduler in originals.values():
        scheduler.set_timesteps(6)
        scheduler.step(torch.ones(2, 3), scheduler.timesteps[0], torch.zeros(2, 3))
    original_specs = {name: asdict(pipe.get_component_spec(name)) for name in originals}
    original_config = dict(pipe.config)
    snapshots = {name: (s.sigmas, s.timesteps, s.step_index, s.shift) for name, s in originals.items()}
    temporary = []
    update_components = pipe.update_components

    def update(**components):
        if isinstance(components["scheduler"], DMADScheduler):
            temporary.extend(components.values())
            if failure == "installation":
                update_components(scheduler=components["scheduler"])
                raise RuntimeError("interrupted installation")
        return update_components(**components)

    monkeypatch.setattr(pipe, "update_components", update)
    generator = torch.Generator().manual_seed(17)

    def execute():
        with dmad_sampling(pipe, generator):
            assert pipe.scheduler.shift == 12.0 and pipe.audio_scheduler.shift == 2.0
            assert pipe.scheduler.generator is pipe.audio_scheduler.generator is generator
            assert pipe.components["scheduler"] is pipe.scheduler
            if failure == "body":
                raise RuntimeError("interrupted generation")

    if failure:
        with pytest.raises(RuntimeError, match="interrupted"):
            execute()
    else:
        execute()
    for name, original in originals.items():
        assert getattr(pipe, name) is pipe.components[name] is original
        sigmas, timesteps, step_index, shift = snapshots[name]
        assert original.sigmas is sigmas and original.timesteps is timesteps
        assert original.step_index == step_index and original.shift == shift
        assert asdict(pipe.get_component_spec(name)) == original_specs[name]
    assert dict(pipe.config) == original_config
    assert all(scheduler.generator is None for scheduler in temporary)


@pytest.mark.parametrize("invalid", [None, SimpleNamespace(device=torch.device("cuda"))])
def test_context_rejects_missing_or_invalid_request_generator_before_touching_pipeline(invalid):
    with pytest.raises(ValueError, match="CPU generator"):
        with dmad_sampling(object(), invalid):
            pytest.fail("An invalid generator must not reach the pipeline")


def test_scheduler_never_falls_back_to_global_randomness():
    scheduler = DMADScheduler()
    scheduler.set_timesteps(4)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError, match="CPU generator"):
        scheduler.step(torch.ones(2, 3), scheduler.timesteps[0], torch.zeros(2, 3))
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("invalid", [None, 0, -1, True, 2.5])
def test_invalid_evaluation_count_is_rejected(invalid):
    with pytest.raises(ValueError, match="positive integer"):
        DMADScheduler().set_timesteps(invalid)
