"""Physical-step jitter sampling without starting Isaac or connecting hardware."""
import importlib.util
from pathlib import Path
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
path=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/w1196_v6/delay_groups.py'
spec=importlib.util.spec_from_file_location('delay_groups_under_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
Sampler=module.EpisodeDelaySampler


def test_shared_profile_preserves_previous_seeded_draws():
    torch.manual_seed(42)
    expected=torch.randint(0,5,(128,),dtype=torch.int)
    torch.manual_seed(42)
    sampler=Sampler(128,'cpu',(0,4),'v6');sampler.resample(torch.arange(128))
    for name in module.JOINTS:torch.testing.assert_close(sampler.for_joint(name),expected)


def test_groups_are_independent_but_shared_within_the_colleague_groups():
    torch.manual_seed(42)
    sampler=Sampler(20000,'cpu',(0,4),'colleague');sampler.resample(torch.arange(20000))
    assert set(sampler.columns)==set(module.JOINTS)
    legs=sampler.for_joint('R1');ankles=sampler.for_joint('L6')
    for name in module.COLLEAGUE_GROUPS['legs']:torch.testing.assert_close(sampler.for_joint(name),legs)
    torch.testing.assert_close(sampler.for_joint('R6'),ankles)
    assert sampler.extra.min()==0 and sampler.extra.max()==4
    assert torch.unique(legs*5+ankles).numel()==25
    assert abs(float(torch.corrcoef(sampler.extra.T.float())[0,1]))<.03


def test_partial_reset_and_fitted_joint_offsets():
    torch.manual_seed(13)
    sampler=Sampler(128,'cpu',(0,4),'colleague');sampler.resample(torch.arange(128))
    before=sampler.extra.clone();sampler.resample(torch.tensor([0,2,5]))
    keep=torch.ones(128,dtype=torch.bool);keep[[0,2,5]]=False
    torch.testing.assert_close(sampler.extra[keep],before[keep])
    # The per-joint fit remains distinct inside a group: R1=0, R3=1, R4=2.
    a=sampler.for_joint('R1');b=sampler.for_joint('R3')+1;c=sampler.for_joint('R4')+2
    torch.testing.assert_close(b-a,torch.ones_like(a));torch.testing.assert_close(c-a,2*torch.ones_like(a))
    assert torch.any((sampler.for_joint('L6')+0)-(sampler.for_joint('R4')+2)!=-2)


def test_per_joint_draws_independently_for_each_env_and_keeps_paired_fits():
    env_ids = torch.arange(1024)
    joint_names = tuple(f'{side}{i}' for side in 'LR' for i in range(1, 7))
    sampler = Sampler(len(env_ids), 'cpu', (0, 4), 'per_joint')
    torch.manual_seed(17)
    expected = torch.randint(0, 5, (len(env_ids), 12), dtype=torch.int)
    torch.manual_seed(17)
    sampler.resample(env_ids)
    for col, joint in enumerate(joint_names):
        torch.testing.assert_close(sampler.for_joint(joint), expected[:, col])

    fitted_knee_delay = 2
    left = sampler.for_joint('L4') + fitted_knee_delay
    right = sampler.for_joint('R4') + fitted_knee_delay
    assert torch.all((left >= 2) & (left <= 6))
    assert torch.all((right >= 2) & (right <= 6))
    # All 25 total-delay pairings should appear, including either knee leading.
    combinations = torch.stack((left, right), dim=1).unique(dim=0)
    assert combinations.shape[0] == 25


def test_per_joint_partial_reset_resamples_only_requested_envs():
    torch.manual_seed(31)
    sampler = Sampler(8, 'cpu', (0, 4), 'per_joint')
    sampler.resample(torch.arange(8))
    before = sampler.extra.clone()
    reset_ids = [5, 0, 3]
    sampler.resample(reset_ids)
    torch.testing.assert_close(sampler.extra[[1, 2, 4, 6, 7]], before[[1, 2, 4, 6, 7]])
    assert (sampler.extra[reset_ids] != before[reset_ids]).any(dim=1).all()


@pytest.mark.parametrize('profile', ['v6', 'colleague', 'per_joint'])
def test_empty_reset_changes_neither_samples_nor_rng(profile):
    sampler=Sampler(8,'cpu',(0,4),profile);before=sampler.extra.clone();state=torch.get_rng_state()
    sampler.resample([])
    torch.testing.assert_close(sampler.extra,before);torch.testing.assert_close(torch.get_rng_state(),state)


@pytest.mark.parametrize('bounds,profile', [((-1,4),'colleague'),((0,5),'colleague'),((1,0),'v6'),((0.,4),'v6'),((0,4),'unknown')])
def test_invalid_contract_rejected(bounds,profile):
    with pytest.raises(ValueError):Sampler(8,'cpu',bounds,profile)
