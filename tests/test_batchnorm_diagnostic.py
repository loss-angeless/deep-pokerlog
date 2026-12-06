import torch
from torch import nn

from scripts.batchnorm_diagnostic import outcome_probabilities, use_pair_statistics


def test_outcome_probabilities_follow_game_rules():
    # Hearts beat clubs; equal suits draw; hearts lose to spades.
    first = torch.tensor([[1.0, 0.0, 0.0]] * 3)
    second = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    expected = torch.eye(3)

    torch.testing.assert_close(outcome_probabilities(first, second), expected)


def test_pair_statistics_do_not_change_checkpoint_buffers():
    model = nn.Sequential(nn.BatchNorm2d(1)).eval()
    batchnorm = model[0]
    original_mean = batchnorm.running_mean.clone()
    original_variance = batchnorm.running_var.clone()
    use_pair_statistics(model)

    with torch.no_grad():
        output = model(torch.tensor([[[[1.0]]], [[[3.0]]]]))

    torch.testing.assert_close(output.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(batchnorm.running_mean, original_mean)
    torch.testing.assert_close(batchnorm.running_var, original_variance)
    assert not model.training and batchnorm.training
