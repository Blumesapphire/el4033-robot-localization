"""Check the revised k=0 update and the legacy checkpoint convention."""
import pytest
torch = pytest.importorskip("torch")
from kalmannet.model import KalmanNet, KalmanNetEstimator


def example():
    # Deliberately nonzero u[0] to verify it cannot cause initial motion.
    u = torch.tensor([[[7., 3.], [0., 0.]]])
    z = torch.tensor([[[[1., 0.]], [[1., 0.]]]])
    mask = torch.ones((1, 2, 1), dtype=torch.bool)
    x0 = torch.zeros((1, 3))
    landmarks = torch.tensor([[2., 0.]])
    return u, z, mask, x0, landmarks, .1


def fixed_gain_model(**kwargs):
    net = KalmanNet(**kwargs)
    # The initial range residual is -1 m, the radial gain is negative.
    # The correction must move the estimate toward the landmark.
    with torch.no_grad():
        net.gain_head[-1].weight.zero_()
        net.gain_head[-1].bias.copy_(torch.tensor([-.5, 0., 0., 0., 0., 0.]))
    return net


def test_initial_measurement_actually_updates():
    net = fixed_gain_model(update_at_zero=True)
    u, z, mask, x0, landmarks, dt = example()
    out, gain = net(u, z, mask, x0, landmarks, dt, return_gains=True)
    assert out.shape == (1, 2, 3)
    assert gain.shape == (1, 2, 3, 2)
    torch.testing.assert_close(out[0, 0, 0], torch.tanh(torch.tensor(.5)))
    torch.testing.assert_close(out[0, 0, 1:], torch.zeros(2))
    assert torch.count_nonzero(gain[:, 0]) > 0
    # Verify that k=0 correction participates in training.
    out[:, 0].square().sum().backward()
    assert net.gain_head[-1].bias.grad.abs().sum() > 0


def test_initial_no_visible_landmark():
    net = fixed_gain_model(update_at_zero=True)
    u, z, mask, x0, landmarks, dt = example()
    mask[:, 0] = False
    z[:, 0] = float("nan")
    out, gain = net(u, z, mask, x0, landmarks, dt, return_gains=True)
    torch.testing.assert_close(out[:, 0], x0)
    assert torch.count_nonzero(gain[:, 0]) == 0
    assert torch.isfinite(out).all()


def test_legacy_checkpoint_keeps_old_behavior(tmp_path):
    net = fixed_gain_model(update_at_zero=True)
    old, new = tmp_path / "old.pt", tmp_path / "new.pt"
    config = {"hidden_size": 48, "embedding_size": 24}
    torch.save({"model_config": config, "model_state": net.state_dict()}, old)
    torch.save({"model_config": {**config, "update_at_zero": True},
                "model_state": net.state_dict()}, new)
    u, z, mask, x0, landmarks, dt = example()
    old_model = KalmanNetEstimator(old).model
    new_model = KalmanNetEstimator(new).model
    assert not old_model.update_at_zero
    assert new_model.update_at_zero
    assert torch.equal(old_model(u, z, mask, x0, landmarks, dt)[:, 0], x0)
    assert not torch.equal(new_model(u, z, mask, x0, landmarks, dt)[:, 0], x0)
