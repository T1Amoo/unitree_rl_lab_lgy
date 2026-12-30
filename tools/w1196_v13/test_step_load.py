"""Short synthetic contact sequences exercising the W1196 per-stance reward."""
import torch

from w1196_v13.step_load_math import StepLoadHistory, sample_quality


def verify_sequences(device='cpu'):
    dt = .02
    hist = StepLoadHistory(10, device, dt, .5)
    full = torch.tensor([100., 50., 50., 50., 50.], device=device).expand(10, 2, 5).clone()
    full[1, 0, 1] = 0.  # Only the right foot is on its lateral edge.
    full[2, 1, 2] = 0.  # Mirror of the previous environment.
    full[3, :, 3] = 0.  # Both feet on heels.
    full[4, :, 1] = 5.  # Exactly the five-percent reference criterion.
    full[5, :, 1] = 15.
    full[6] *= .1       # Insufficient total vertical load.
    weight = full.new_full((10,), 100.)
    duration = full.new_full((10, 1), .20)
    air = full.new_full((10, 2), .30)
    air[7] = .02         # A previously interrupted stance, with only a short gap.
    forward = torch.ones(10, device=device, dtype=torch.bool)
    forward[9] = False
    elapsed = torch.zeros_like(air)
    previous = torch.zeros_like(air)
    per_sample = sample_quality(full, weight)
    assert 0. < per_sample[4, 0] < per_sample[5, 0]
    torch.testing.assert_close(per_sample[5, 0], full.new_tensor(1.))
    for tick in range(1, 11):
        sample = full.clone()
        if tick != 5:
            sample[8, :, 1] = 0.  # A single good frame.
        credit = hist.update(sample, elapsed + tick * dt, previous, air, duration, weight, forward)
        assert not credit.any(), 'An incomplete step earned a score'
    credit = hist.update(full, elapsed, previous + .20, air, duration, weight, forward)
    torch.testing.assert_close(credit[:4], full.new_tensor([1., .25, .25, 0.]))
    torch.testing.assert_close(credit[4:6], per_sample[4:6, 0])
    assert credit[6] == 0. and credit[7] == 0. and 0. < credit[8] < .3 and credit[9] == 0.
    # Missing the entire midstance by making many short taps cannot earn credit.
    hist.reset([0])
    for _ in range(4):
        for tick in range(1, 5):
            hist.update(full, elapsed + tick * dt, previous, air, duration, weight, forward)
        credit = hist.update(full, elapsed, previous + .08, air, duration, weight, forward)
        assert credit[0] == 0.
    # A command change mid-stance invalidates the step, even if the same command returns.
    hist.reset()
    for tick in range(1, 11):
        current = forward.clone()
        if tick == 4:
            current[0] = False
        hist.update(full, elapsed + tick * dt, previous, air, duration, weight, current)
    credit = hist.update(full, elapsed, previous + .20, air, duration, weight, forward)
    assert credit[0] == 0. and credit[1] == .25
    hist.reset([2])
    credit = hist.update(full, elapsed, previous, air, duration, weight, forward)
    assert credit[2] == 0. and credit[1] == .25
    for _ in range(34):
        credit = hist.update(full, elapsed, previous, air, duration, weight, forward)
    assert not credit.any(), 'Previously good steps left a standing or missing foot with a positive score'
    return dict(weakest_half_monotonic=True, both_axes_required=True, scores_per_foot_verified=True,
                single_good_frame_diluted=True, incomplete_steps_rejected=True, command_reset_and_expiry=True)


def test_step_load_sequences():
    verify_sequences()


if __name__ == '__main__':
    print(verify_sequences())
