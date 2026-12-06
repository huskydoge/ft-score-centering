"""FT RL code (ft/): the nanochat Feedback Transformer's exact decoding against converged parallel
passes, replay, the sampler perturbations, and the policy-gradient corrections (TIS, SC, PPO)."""

import pytest
import torch

from ft.losses import Correction, group_advantages, policy_loss


def test_corrections_reduce_to_the_policy_gradient_without_mismatch():
    torch.manual_seed(9)
    logits = torch.randn(4, 3, 6, dtype=torch.float64, requires_grad=True)
    tokens = torch.randint(0, 6, (4, 3))
    advantages = torch.randn(4, dtype=torch.float64)
    sampler = logits.detach().log_softmax(-1)
    gradients = []
    for correction in (Correction(), Correction(tis=2.0), Correction(center=True), Correction(tis=2.0, center=True)):
        logits.grad = None
        policy_loss(logits.log_softmax(-1), sampler, tokens, advantages, correction)[0].backward()
        gradients.append(logits.grad.clone())
    for gradient in gradients[1:]:
        torch.testing.assert_close(gradient, gradients[0], rtol=1e-10, atol=1e-12)


def test_centering_removes_the_drift_of_a_mismatched_trainer():
    """With a constant advantage the true gradient is zero; plain REINFORCE on a mismatched p has
    expectation -E_q[grad log p] != 0, which exact centering cancels."""
    torch.manual_seed(10)
    logits = torch.randn(1, 1, 5, dtype=torch.float64, requires_grad=True)
    sampler = (logits.detach() + torch.randn(1, 1, 5, dtype=torch.float64)).log_softmax(-1)
    q = sampler.exp()[0, 0]
    expected = {}
    for name, correction in (("plain", Correction()), ("center", Correction(center=True))):
        total = torch.zeros_like(logits)
        for token in range(5):
            logits.grad = None
            policy_loss(logits.log_softmax(-1), sampler, torch.tensor([[token]]), torch.ones(1, dtype=torch.float64),
                        correction)[0].backward()
            total += q[token] * logits.grad
        expected[name] = total
    assert expected["plain"].abs().max() > 1e-3
    torch.testing.assert_close(expected["center"], torch.zeros_like(logits), rtol=0, atol=1e-12)


@pytest.mark.parametrize("cap", [1.2, 2.0])
def test_truncated_is_centering_subtracts_the_weighted_mean_score(cap):
    """With a capped IS weight w = min(p/q, c) and a constant advantage, the expected gradient
    E_q[w grad log p] is not zero when the cap binds. Centering subtracts E_q[w grad log p] (the
    weighted mean) and cancels it; subtracting the unweighted E_q[grad log p] would not."""
    torch.manual_seed(11)
    logits = torch.randn(1, 1, 6, dtype=torch.float64, requires_grad=True)
    sampler = (logits.detach() + 1.5 * torch.randn(1, 1, 6, dtype=torch.float64)).log_softmax(-1)
    q, p = sampler.exp()[0, 0], logits.detach().softmax(-1)[0, 0]
    assert (p / q > cap).any()
    expected = {}
    for center in (False, True):
        total = torch.zeros_like(logits)
        for token in range(6):
            logits.grad = None
            policy_loss(logits.log_softmax(-1), sampler, torch.tensor([[token]]), torch.ones(1, dtype=torch.float64),
                        Correction(tis=cap, center=center))[0].backward()
            total += q[token] * logits.grad
        expected[center] = total
    assert expected[False].abs().max() > 1e-3
    torch.testing.assert_close(expected[True], torch.zeros_like(logits), rtol=0, atol=1e-12)
    # The unweighted alternative leaves (E_q[w s] - E_q[s]) behind.
    jac = torch.autograd.functional.jacobian(lambda z: z.log_softmax(-1), logits.detach()[0, 0])
    w = torch.minimum(p / q, torch.full_like(p, cap))
    unweighted_residual = -((q * w)[:, None] * jac).sum(0) + (q[:, None] * jac).sum(0)
    assert unweighted_residual.abs().max() > 1e-3


def test_group_advantages_sum_to_zero_per_group():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    advantages = group_advantages(rewards, 4)
    torch.testing.assert_close(advantages[4:], torch.zeros(4))
    torch.testing.assert_close(advantages[:4].sum(), torch.tensor(0.0))
    assert advantages[0] > 0 > advantages[1]


def nanochat_tiny():
    from ft import nanochat_fbt as nc
    torch.manual_seed(12)
    model = nc.NanoChatFBT(nc.Config(vocab_size=50, n_layer=2, n_head=2, n_kv_head=2, n_embd=16, sequence_len=64)).double()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    model.transformer.wte.weight.data.normal_()
    return model


def padded_batch(device="cpu"):
    from ft.nanochat_fbt import left_pad
    g = torch.Generator().manual_seed(13)
    rows = [torch.randint(1, 50, (n,), generator=g).tolist() for n in (5, 3, 7)]
    return left_pad(rows, 0, device)


def test_nanochat_exact_decoding_matches_converged_passes_with_left_padding():
    from ft.nanochat_fbt import exact_logits, sample
    model = nanochat_tiny()
    prompt, valid = padded_batch()
    response = torch.randint(1, 50, (3, 6), generator=torch.Generator().manual_seed(14))
    with torch.no_grad():
        exact, states = exact_logits(model, prompt, valid, response)
        ids = torch.cat([prompt, response], 1)
        full_valid = torch.cat([valid, torch.ones_like(response, dtype=torch.bool)], 1)
        feedback = torch.zeros_like(full_valid)
        feedback[:, prompt.shape[1]:] = True
        width = prompt.shape[1]
        converged = model.parallel_logits(ids, full_valid, feedback, 8)[:, width - 1:-1]
        torch.testing.assert_close(converged, exact, rtol=1e-9, atol=1e-9)
        assert (model.parallel_logits(ids, full_valid, feedback, 2)[:, width - 1:-1] - exact).abs().max() > 1e-4
        replay = model.parallel_logits(ids, full_valid, feedback, 1, states)[:, width - 1:-1]
        torch.testing.assert_close(replay, exact, rtol=1e-9, atol=1e-9)
        # Each row must match the same prompt decoded alone, without padding.
        for row in range(3):
            keep = valid[row]
            alone, _ = exact_logits(model, prompt[row:row + 1, keep], valid[row:row + 1, keep], response[row:row + 1])
            torch.testing.assert_close(alone[0], exact[row], rtol=1e-9, atol=1e-9)
    out = sample(model, prompt, valid, 6, stop=49, generator=torch.Generator().manual_seed(15))
    with torch.no_grad():
        logits, states = exact_logits(model, prompt, valid, out["response"])
    mask = out["mask"]
    torch.testing.assert_close(out["logprobs"][mask], logits.log_softmax(-1)[mask], rtol=1e-8, atol=1e-8)
    with torch.enable_grad():
        graded, _ = exact_logits(model, prompt, valid, response)
    torch.testing.assert_close(graded, exact, rtol=1e-12, atol=1e-12)


def test_nanochat_conversion_starts_as_the_plain_model():
    from ft.nanochat_fbt import Fusion
    model = nanochat_tiny()
    model.fusion = Fusion(16).double()
    prompt, valid = padded_batch()
    feedback = torch.ones_like(valid)
    with torch.no_grad():
        plain = model.parallel_logits(prompt, valid, feedback, 1)
        torch.testing.assert_close(model.parallel_logits(prompt, valid, feedback, 3), plain, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("correction", [Correction(), Correction(tis=2.0), Correction(center=True),
                                        Correction(tis=2.0, center=True)])
def test_topk_loss_with_the_whole_vocabulary_is_the_full_loss(correction):
    from ft.losses import topk_policy_loss
    torch.manual_seed(16)
    logits = torch.randn(4, 3, 6, dtype=torch.float64, requires_grad=True)
    sampler = (logits.detach() + 0.5 * torch.randn(4, 3, 6, dtype=torch.float64)).log_softmax(-1)
    tokens = torch.randint(0, 6, (4, 3))
    advantages = torch.randn(4, dtype=torch.float64)
    gradients = []
    for full in (True, False):
        logits.grad = None
        logp = logits.log_softmax(-1)
        if full:
            loss = policy_loss(logp, sampler, tokens, advantages, correction)[0]
        else:
            head, ids = sampler.topk(6, -1)
            loss = topk_policy_loss(logp, ids, head, sampler.gather(-1, tokens[..., None])[..., 0], tokens, advantages,
                                    torch.ones(4, 3, dtype=torch.bool), correction)[0]
        loss.backward()
        gradients.append(logits.grad.clone())
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-6, atol=1e-8)


def test_gumbel_sampling_couples_equal_samplers_and_matches_the_exact_likelihood():
    from ft.nanochat_fbt import exact_logits, sample
    model = nanochat_tiny()
    prompt, valid = padded_batch()
    runs = [sample(model, prompt, valid, 6, stop=49, generator=torch.Generator().manual_seed(17), gumbel=True)
            for _ in range(2)]
    assert torch.equal(runs[0]["response"], runs[1]["response"])
    with torch.no_grad():
        logits, _ = exact_logits(model, prompt, valid, runs[0]["response"])
    mask = runs[0]["mask"]
    torch.testing.assert_close(runs[0]["logprobs"][mask], logits.log_softmax(-1)[mask], rtol=1e-8, atol=1e-8)


def test_sampling_options_log_the_distribution_they_sample_from():
    from ft.nanochat_fbt import exact_logits, sample
    model = nanochat_tiny()
    prompt, valid = padded_batch()
    hot = sample(model, prompt, valid, 6, stop=49, generator=torch.Generator().manual_seed(20), temperature=2.0)
    with torch.no_grad():
        logits, _ = exact_logits(model, prompt, valid, hot["response"])
    torch.testing.assert_close(hot["logprobs"][hot["mask"]], (logits / 2).log_softmax(-1)[hot["mask"]], rtol=1e-8, atol=1e-8)
    cut = sample(model, prompt, valid, 6, stop=49, generator=torch.Generator().manual_seed(21), sample_topk=3)
    assert (torch.isfinite(cut["logprobs"]).sum(-1) == 3).all()
    picked = cut["logprobs"].gather(-1, cut["response"][..., None])[..., 0]
    assert torch.isfinite(picked[cut["mask"]]).all()


def test_state_and_kv_transforms_change_only_the_sampler():
    from ft.nanochat_fbt import sample
    from ft.sampler import uniform_quantize
    model = nanochat_tiny()
    prompt, valid = padded_batch()
    runs = [sample(model, prompt, valid, 6, stop=49, generator=torch.Generator().manual_seed(22), gumbel=True, **options)
            for options in ({}, {"state_transform": lambda x: x}, {"state_transform": lambda x: uniform_quantize(x, 2)},
                            {"kv_transform": lambda x: uniform_quantize(x, 2)})]
    torch.testing.assert_close(runs[1]["logprobs"], runs[0]["logprobs"])
    width = 2  # the second response token is the first to read a transformed state
    assert (runs[2]["logprobs"][:, :1] == runs[0]["logprobs"][:, :1]).all()
    assert (runs[2]["logprobs"][:, 1:width] != runs[0]["logprobs"][:, 1:width]).any()
    assert (runs[3]["logprobs"][:, :1] != runs[0]["logprobs"][:, :1]).any()


def test_weight_quantizers_round_to_their_grids_and_noise_stays_fixed():
    from ft.sampler import Perturbation, SamplerSpec, fp8_weights, int8_weights
    torch.manual_seed(23)
    x = torch.randn(4096)
    assert int8_weights(x).unique().numel() <= 255
    assert (int8_weights(x) - x).abs().max() <= x.abs().max() / 127
    rounded = fp8_weights(x)
    assert rounded.unique().numel() < 512 and (rounded - x).abs().max() <= 0.07 * x.abs().max()
    perturb = Perturbation(SamplerSpec(weight_noise=0.1))
    state = {"a": torch.zeros(1000), "b": torch.zeros(1000)}
    first, again = perturb(state), perturb({"a": torch.ones(1000), "b": torch.zeros(1000)})
    torch.testing.assert_close(again["a"] - 1, first["a"])
    assert abs(first["a"].std().item() - 0.1) < 0.02 and not torch.equal(first["a"], first["b"])


def test_per_channel_scales_selected_tensors_and_activation_hooks():
    from ft.sampler import Perturbation, SamplerSpec, int8_weights, sample_with
    torch.manual_seed(25)
    x = torch.randn(8, 512) * torch.logspace(-2, 0, 8)[:, None]
    per_row = int8_weights(x, per_channel=True)
    assert ((per_row - x).abs() <= x.abs().amax(-1, keepdim=True) / 254 + 1e-7).all()
    assert (per_row - x).abs()[0].max() < (int8_weights(x) - x).abs()[0].max()
    model = nanochat_tiny()
    state = model.state_dict()
    blocks = Perturbation(SamplerSpec(weights="int8", weight_scale="channel", quantized="blocks"))(state)
    for name, value in state.items():
        assert torch.equal(blocks[name], value.float()) != name.startswith("transformer.h.")
    prompt, valid = padded_batch()
    run = lambda spec: sample_with(spec, model, prompt, valid, 6, 49, torch.Generator().manual_seed(26), 8, gumbel=True)
    plain, quantized = run(SamplerSpec()), run(SamplerSpec(act_bits=4))
    assert not torch.equal(quantized["logprobs"], plain["logprobs"])
    torch.testing.assert_close(run(SamplerSpec())["logprobs"], plain["logprobs"])


def test_count_sketch_preserves_inner_products_and_the_estimator_removes_the_noise_floor():
    from ft.mismatch_probe import CountSketch
    from ft.analysis.summarize_probes import squared_mean_norm
    torch.manual_seed(24)
    params = [torch.zeros(200_000), torch.zeros(300_000)]
    sketch = CountSketch(params, 2 ** 16, 0, "cpu")
    a, b = [torch.randn(p.shape) for p in params], [torch.randn(p.shape) for p in params]
    b = [0.6 * x + 0.8 * y for x, y in zip(a, b)]
    sa, sb = torch.zeros(2 ** 16), torch.zeros(2 ** 16)
    sketch.add(sa, a)
    sketch.add(sb, b)
    assert abs(torch.nn.functional.cosine_similarity(sa, sb, 0).item() - 0.6) < 0.02
    mean = torch.randn(2000)
    samples = mean / mean.norm() + 3 * torch.randn(64, 2000) / 2000 ** 0.5
    assert abs(squared_mean_norm(samples).item() - 1) < 0.25
    assert samples.mean(0).norm().item() ** 2 > 1.05


def test_gae_with_unit_lambda_gives_return_minus_value_and_stops_at_the_mask():
    from ft.critic import gae
    values = torch.tensor([[0.1, 0.2, 0.3, 0.9], [0.5, 0.4, 0.0, 0.0]])
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    rewards = torch.tensor([1.0, 0.0])
    advantages, returns = gae(values, rewards, mask, gamma=1.0, lam=1.0)
    torch.testing.assert_close(returns, torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))
    torch.testing.assert_close(advantages, (returns - values) * mask)
    one_step, _ = gae(values, rewards, mask, gamma=1.0, lam=0.0)
    torch.testing.assert_close(one_step[0], torch.tensor([0.1, 0.1, 0.6, 0.1]))


def test_ppo_scale_is_one_on_policy_and_drops_tokens_past_the_clip():
    from ft.critic import ppo_scale
    old = torch.zeros(1, 4)
    logp = torch.log(torch.tensor([[1.0, 1.5, 1.5, 0.5]]))
    advantages = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    torch.testing.assert_close(ppo_scale(old, old, advantages, 0.2), torch.ones(1, 4))
    torch.testing.assert_close(ppo_scale(logp, old, advantages, 0.2), torch.tensor([[1.0, 0.0, 1.5, 0.0]]))


def test_topk_loss_with_token_advantages_equal_across_tokens_is_the_sequence_loss():
    from ft.losses import topk_policy_loss
    torch.manual_seed(18)
    logp = torch.randn(4, 3, 6, dtype=torch.float64).log_softmax(-1)
    sampler = (logp + 0.5 * torch.randn(4, 3, 6, dtype=torch.float64)).log_softmax(-1)
    tokens = torch.randint(0, 6, (4, 3))
    head, ids = sampler.topk(6, -1)
    token_logq = sampler.gather(-1, tokens[..., None])[..., 0]
    advantages, mask = torch.randn(4, dtype=torch.float64), torch.ones(4, 3, dtype=torch.bool)
    sequence = topk_policy_loss(logp, ids, head, token_logq, tokens, advantages, mask, Correction(center=True))[0]
    per_token = topk_policy_loss(logp, ids, head, token_logq, tokens, advantages[:, None].expand(4, 3), mask,
                                 Correction(center=True))[0]
    torch.testing.assert_close(per_token, sequence)


@pytest.mark.parametrize("tis", [None, 1.5])
def test_ppo_centering_removes_the_drift_of_the_clipped_surrogate(tis):
    """Off the old policy, PPO's clip changes each token's effective weight; centering under that
    weight leaves a constant advantage with zero expected gradient, centering under q alone does not."""
    from ft.losses import topk_policy_loss
    torch.manual_seed(20)
    logits = torch.randn(1, 1, 6, dtype=torch.float64, requires_grad=True)
    sampler = (logits.detach() + 0.6 * torch.randn(1, 1, 6, dtype=torch.float64)).log_softmax(-1)
    old_full = (logits.detach() + 0.6 * torch.randn(1, 1, 6, dtype=torch.float64)).log_softmax(-1)
    head, ids = sampler.topk(6, -1)
    old_head = old_full.gather(-1, ids)
    old_tail = torch.full((1, 1), 1e-6, dtype=torch.float64).log()
    q, mask = sampler.exp()[0, 0], torch.ones(1, 1, dtype=torch.bool)
    for sign in (1.0, -1.0):
        expected = {}
        for center in (False, True):
            total = torch.zeros_like(logits)
            for token in range(6):
                tokens = torch.tensor([[token]])
                logits.grad = None
                old = (old_full.gather(-1, tokens[..., None])[..., 0], old_head, old_tail)
                topk_policy_loss(logits.log_softmax(-1), ids, head, sampler[..., token], tokens,
                                 torch.full((1, 1), sign, dtype=torch.float64), mask,
                                 Correction(tis=tis, center=center), old, 0.2)[0].backward()
                total += q[token] * logits.grad
            expected[center] = total
        assert expected[False].abs().max() > 1e-3
        torch.testing.assert_close(expected[True], torch.zeros_like(logits), rtol=0, atol=1e-12)


def test_the_value_head_starts_at_zero_on_the_states_that_predict_each_response_token():
    from ft.critic import ValueHead, response_states
    from ft.nanochat_fbt import exact_logits, sample
    model = nanochat_tiny()
    prompt, valid = padded_batch()
    rollout = sample(model, prompt, valid, 5, stop=49, generator=torch.Generator().manual_seed(19))
    features = response_states(rollout["states"], prompt.shape[1], rollout["response"].shape[1])
    assert features.shape[:2] == rollout["response"].shape
    with torch.no_grad():
        logits, _ = exact_logits(model, prompt, valid, rollout["response"])
    torch.testing.assert_close(model.readout(features), logits)
    assert not ValueHead(features.shape[-1])(features).any()


def test_decompose_splits_the_error_along_the_gradient_chain():
    from ft.rl_nanochat import decompose
    gradients = {"plain": torch.tensor([1.0, 3.0]), "centered": torch.tensor([1.0, 1.0]),
                 "reweighted": torch.tensor([1.0, 0.5]), "exact": torch.tensor([1.0, 0.0])}
    parts = decompose(gradients, ("drift", "reweight", "score"))
    assert parts["drift_share"] == pytest.approx(8 / 9) and parts["reweight_share"] == pytest.approx(1 / 18)
    assert parts["drift_norm"] == pytest.approx(2.0) and parts["score_norm"] == pytest.approx(0.5)
    assert parts["cosine_centered_exact"] == pytest.approx(2 ** -0.5)
    two = decompose({k: gradients[k] for k in ("plain", "centered", "exact")}, ("drift", "score"))
    assert two["drift_share"] == pytest.approx(0.8) and "reweight_share" not in two

def test_weight_noise_offsets_every_parameter_by_its_relative_scale_and_follows_the_trainer():
    import copy
    from ft.rl_nanochat import shift_weights, weight_offset
    model = nanochat_tiny()
    offset = weight_offset(model, 0.1, 3)
    for n, p in model.named_parameters():
        assert offset[n].std() == pytest.approx(0.1 * p.square().mean().sqrt().item(), rel=0.5)
    torch.testing.assert_close(weight_offset(model, 0.1, 3), offset)
    sampler = copy.deepcopy(model)
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    shift_weights(sampler, model, offset)
    for (n, p), q in zip(sampler.named_parameters(), model.parameters()):
        torch.testing.assert_close(p, q + offset[n])
    shift_weights(sampler, model, weight_offset(model, 0.0, 3))
    for p, q in zip(sampler.parameters(), model.parameters()):
        torch.testing.assert_close(p, q)


def test_accumulator_sums_probes_and_restarts_its_window():
    from ft.rl_nanochat import Accumulator
    acc = Accumulator(2)
    exact = torch.tensor([1.0, 0.0])
    first = acc.add(torch.tensor([1.0, 1.0]), exact, torch.tensor([0.0, 1.0]))
    assert first["cosine_total"] == pytest.approx(2 ** -0.5) and "cosine_window" not in first
    assert first["drift_coherence"] == pytest.approx(1.0)
    second = acc.add(torch.tensor([1.0, -1.0]), exact, torch.tensor([0.0, -1.0]))
    assert second["cosine_total"] == pytest.approx(1.0) and second["cosine_window"] == pytest.approx(1.0)
    assert second["drift_total_norm"] == pytest.approx(0.0) and second["drift_coherence"] == pytest.approx(0.0)
    third = acc.add(torch.tensor([0.0, 1.0]), exact, torch.tensor([0.0, 1.0]))
    assert third["drift_total_norm"] == pytest.approx(1 / 3) and "cosine_window" not in third
    fourth = acc.add(torch.tensor([0.0, 1.0]), exact, torch.tensor([0.0, 1.0]))
    assert fourth["cosine_window"] == pytest.approx(0.0) and fourth["drift_window_norm"] == pytest.approx(1.0)


@pytest.mark.parametrize("tis", [None, 2.0])
def test_token_gated_ppo_centering_matches_entry_gating_on_policy_and_stops_at_the_clip(tis):
    from ft.losses import topk_policy_loss
    torch.manual_seed(21)
    logits = torch.randn(4, 3, 6, dtype=torch.float64, requires_grad=True)
    sampler = (logits.detach() + 0.3 * torch.randn(4, 3, 6, dtype=torch.float64)).log_softmax(-1)
    head, ids = sampler.topk(4, -1)
    tokens = torch.multinomial(sampler.exp().view(-1, 6), 1).view(4, 3)
    mask, advantages = torch.ones(4, 3, dtype=torch.bool), torch.tensor([1.0, -1.0, 0.5, -2.0], dtype=torch.float64)

    def grad(old_logp, gate):
        logits.grad = None
        logp = logits.log_softmax(-1)
        old_head = old_logp.gather(-1, ids)
        old = (old_logp.gather(-1, tokens[..., None])[..., 0], old_head,
               (1 - old_head.exp().sum(-1)).clamp_min(1e-6).log())
        topk_policy_loss(logp, ids, head, sampler.gather(-1, tokens[..., None])[..., 0], tokens, advantages, mask,
                         Correction(tis=tis, center=True, center_gate=gate), old, 0.2)[0].backward()
        return logits.grad.clone()

    current = logits.detach().log_softmax(-1)
    torch.testing.assert_close(grad(current, "token"), grad(current, "entry"))
    # Old log-probabilities that put every sampled token past the clip in its advantage's direction.
    shift = torch.where(advantages > 0, -1.0, 1.0)[:, None, None]
    pushed = (logits.detach() + shift * 3 * torch.nn.functional.one_hot(tokens, 6)).log_softmax(-1)
    assert grad(pushed, "token").abs().max() == 0
    assert grad(pushed, "entry").abs().max() > 1e-3
