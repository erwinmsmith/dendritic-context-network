import numpy as np
import pytest
import torch

from benchmarks.cognitive import SUITES, TrialSource, collate, event_masks, loss_weights, score_choice
from benchmarks.models import MODEL_NAMES, ImagePresentation, make_model, matched_hidden
from benchmarks.permuted_mnist import continual_metrics, initialize_task_preferences, permutations


@pytest.mark.integration
@pytest.mark.parametrize("suite", list(SUITES))
def test_official_tasks_shapes_labels_and_reproducibility(suite):
    pytest.importorskip("neurogym")
    source, repeat = TrialSource(suite, seed=17), TrialSource(suite, seed=17)
    try:
        trials = []
        for i in range(len(source.names)):
            a, b = source.trial(i), repeat.trial(i)
            np.testing.assert_array_equal(a.x, b.x)
            np.testing.assert_array_equal(a.target, b.target)
            assert a.x.shape[1] == source.input_size
            assert a.context.shape[1] == source.context_size
            assert 0 <= a.target.min() <= a.target.max() < source.output_size
            assert a.decision.any()
            trials.append(a)
        _x, _c, _y, valid, decision = collate(trials)
        weights = loss_weights(valid, decision)
        torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
        assert not weights[~valid].any()
    finally:
        source.close()
        repeat.close()


@pytest.mark.integration
def test_nogo_is_a_decision_not_padding():
    pytest.importorskip("neurogym")
    source = TrialSource("matching", seed=0)
    try:
        trials = [source.trial(0) for _ in range(30)]
        nogo = [trial for trial in trials if not trial.target.any()]
        assert nogo
        assert all(t.decision.any() for t in nogo)
        batch = collate(nogo)
        assert loss_weights(batch[3], batch[4])[batch[4]].sum() > 0
    finally:
        source.close()


def test_schedules_continue_across_chunks():
    full = event_masks(10, 2, 2, [1], [3, 4], "cpu")[1]
    chunk = event_masks(5, 2, 2, [1], [3, 4], "cpu", offset=5)[1]
    assert torch.equal(full[5:], chunk)


def test_permutations_and_forgetting():
    p = permutations(3, 3, size=10)
    assert torch.equal(p[0], torch.arange(10))
    assert all(torch.equal(torch.sort(v).values, torch.arange(10)) for v in p)
    assert not torch.equal(p[0], p[1])
    metrics = continual_metrics([[0.9, np.nan], [0.6, 0.8]])
    assert metrics["average_accuracy"] == pytest.approx(0.7)
    assert metrics["forgetting"] == pytest.approx(0.3)
    assert metrics["backward_transfer"] == pytest.approx(-0.3)


def test_choice_commits_first_response_and_counts_nogo():
    assert score_choice(torch.tensor([0, 2, 1]), 2)
    assert not score_choice(torch.tensor([0, 2, 1]), 1)
    assert score_choice(torch.tensor([0, 0, 0]), 0)
    assert not score_choice(torch.tensor([0, 1, 0]), 0)


@pytest.mark.parametrize("kind", MODEL_NAMES)
def test_comparison_models_and_parameter_matching(kind):
    hidden = matched_hidden(kind, 5, 2, 3, 2, 20000)
    model = make_model(kind, 5, 2, hidden, 3)
    assert abs(sum(p.numel() for p in model.parameters()) - 20000) < 1000
    x, c = torch.randn(4, 2, 5), torch.randn(4, 2, 2)
    out, _ = model(x, c)
    assert out.shape == (4, 2, 3)
    out.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.integration
@pytest.mark.parametrize("suite", list(SUITES))
def test_extended_delays(suite):
    pytest.importorskip("neurogym")
    normal, delayed = TrialSource(suite, seed=31), TrialSource(suite, seed=31, delay_scale=2)
    try:
        for i in range(len(normal.names)):
            original, longer = normal.trial(i), delayed.trial(i)
            assert len(longer.x) >= len(original.x)
            assert longer.decision.sum() == original.decision.sum()
    finally:
        normal.close()
        delayed.close()


def test_sru_chunk_state_matches_whole_sequence():
    model = make_model("sru", 5, 2, [7, 7], 3)
    x, c = torch.randn(6, 2, 5), torch.randn(6, 2, 2)
    whole, _ = model(x, c)
    first, state = model(x[:2], c[:2])
    last, _ = model(x[2:], c[2:], state)
    torch.testing.assert_close(torch.cat((first, last)), whole)


def test_spline_constant_coefficients_partition_unity():
    from benchmarks.neuron_baselines import SplineKAN

    layer = SplineKAN(1, 1)
    with torch.no_grad():
        layer.base.weight.zero_()
        layer.spline.weight.fill_(1)
    x = torch.linspace(-1.0, 1.0, 31).unsqueeze(-1)
    torch.testing.assert_close(layer(x), torch.ones_like(x))


def test_spread_and_validation_checkpoint_restore():
    from benchmarks.cognitive import ValidationStop, initialize_soma_rates

    model = make_model("dcn", 5, 2, [3, 1], 3)
    before = {name: p.clone() for name, p in model.named_parameters()}
    initialize_soma_rates(model, 0.3, 0.2)
    torch.testing.assert_close(model.layers[0].lambda_s, torch.tensor([0.1, 0.3, 0.5]))
    torch.testing.assert_close(model.layers[1].lambda_s, torch.tensor([0.3]))
    for name, p in model.named_parameters():
        if not name.endswith("logit_lambda_s"):
            torch.testing.assert_close(p, before[name])
    opt = torch.optim.Adam(model.parameters())
    stop = ValidationStop(2, 0.01)
    assert not stop.observe(0.80, 100, model, opt)
    with torch.no_grad():
        model.layers[0].alpha.fill_(2.0)
    assert not stop.observe(0.805, 200, model, opt)
    with torch.no_grad():
        model.layers[0].alpha.fill_(3.0)
    assert stop.observe(0.79, 300, model, opt)
    assert stop.best_step == 200
    model.load_state_dict(stop.weights)
    torch.testing.assert_close(model.layers[0].alpha, torch.full((3,), 2.0))


@pytest.mark.parametrize("kind", ["dcn", "active-dendrites"])
@pytest.mark.parametrize("sharp", [False, True])
def test_task_preference_gains(kind, sharp):
    model = ImagePresentation(kind, 10, [12, 12], 4)
    params = list(model.parameters())
    initialize_task_preferences(model, 2, sharp)
    floor = 0.01 if sharp else 0.1
    assert all(p is q and p.requires_grad for p, q in zip(params, model.parameters(), strict=True))
    if kind == "dcn":
        for layer in model.encoder.layers:
            dendrite = (1 - (1 - layer.lambda_d) ** 4) * layer.dendrite(torch.eye(10)).tanh()
            gain = layer.alpha + layer.gamma * dendrite
            expected = torch.where(gain > 1, 2 - floor, floor)
            torch.testing.assert_close(gain, expected)
            assert ((gain > 1).sum(0) == 2).all()
    else:
        for layer in model.encoder.blocks:
            responses = layer.segments(torch.eye(10)).unflatten(-1, (-1, 4))
            gain = responses.gather(-1, responses.abs().argmax(-1, keepdim=True)).squeeze(-1).sigmoid()
            torch.testing.assert_close(gain, torch.where(gain > 0.5, 1 - floor / 2, floor / 2))
            assert ((gain > 0.5).sum(0) == 2).all()
