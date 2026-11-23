"""Exactness check for the torch tree_fa3 replacement in tau2_bridge.

Builds a tiny Qwen3 with GQA, packs three samples sharing a prefix into a
TRL TreeRow, runs one tree-packed forward, and compares every trained-token
NLL against ordinary per-sample causal forwards of the same weights.
"""
import copy
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from tau2_bridge import _install_tree_attention_torch  # noqa: F401  (runs at import)
from trl.trainer.async_grpo_trainer import TREE_ATTENTION, TreeRow, unpad_tree


def build_cfg():
    return Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )


def make_pair(dtype, device):
    cfg = build_cfg()
    tree = Qwen3ForCausalLM._from_config(cfg, attn_implementation=TREE_ATTENTION)
    ref = Qwen3ForCausalLM._from_config(build_cfg(), attn_implementation="sdpa")
    ref.load_state_dict(copy.deepcopy(tree.state_dict()))
    tree, ref = tree.to(device=device, dtype=dtype).eval(), ref.to(device=device, dtype=dtype).eval()
    assert tree.config._attn_implementation == TREE_ATTENTION, tree.config._attn_implementation
    return tree, ref


def build_samples():
    g = torch.Generator().manual_seed(0)
    prefix = torch.randint(10, 120, (6,), generator=g)
    a = torch.randint(10, 120, (3,), generator=g)
    b = torch.randint(10, 120, (2,), generator=g)
    c = torch.randint(10, 120, (1,), generator=g)
    seqs = [torch.cat([prefix, a]), torch.cat([prefix, b]), torch.cat([prefix, a, c])]
    samples = []
    for i, ids in enumerate(seqs):
        n = len(ids)
        samples.append({
            "input_ids": ids,
            "completion_mask": torch.ones(n, dtype=torch.long),
            "old_log_probs": torch.zeros(n),
            "sampling_mask": [[] for _ in range(n)],
            "sampler_ids": torch.zeros((n, 0), dtype=torch.long),
            "sampler_log_probs": torch.zeros((n, 0)),
            "advantage": 1.0,
            "group_id": 0,
        })
    return seqs, samples


def run(dtype, device, tol):
    tree, ref = make_pair(dtype, device)
    seqs, samples = build_samples()
    row = TreeRow()
    for s in samples:
        row.add(s)
    packed = row.pack()

    # exactly what the trainer hands the model: unpad_tree slices the row's
    # inter-rank padding off; input_ids/position_ids keep the batch dim
    batch = {k: v.unsqueeze(0) for k, v in packed.items()}
    fwd = unpad_tree(batch)
    fwd["input_ids"] = batch["input_ids"].to(device)
    fwd["position_ids"] = batch["position_ids"].to(device)
    with torch.no_grad():
        logits = tree(**fwd).logits[0].float()
        logp = logits.log_softmax(-1)
        ti, lab = packed["token_index"].to(device), packed["shift_labels"].to(device)
        tree_nll = -logp[ti].gather(1, lab[ti][:, None]).squeeze(1)

        ref_nll = []
        for ids in seqs:
            ids = ids.to(device)
            with torch.no_grad():
                rl = ref(input_ids=ids[None]).logits[0].float().log_softmax(-1)
            ref_nll.append(-rl[:-1].gather(1, ids[1:, None]).squeeze(1))
        ref_nll = torch.cat(ref_nll)

    assert tree_nll.shape == ref_nll.shape, (tree_nll.shape, ref_nll.shape)
    diff = (tree_nll - ref_nll).abs().max().item()
    print("%s/%s: packed=%d tokens, segments=%d, trained=%d, max|dNLL|=%.3e (tol %.0e)"
          % (dtype, device, len(packed["input_ids"]), len(packed["tree_cu_seqlens_q"]) - 1,
             len(ti), diff, tol), flush=True)
    print("   tree_nll[:6]=%s" % [round(x, 4) for x in tree_nll[:6].tolist()])
    print("   ref_nll [:6]=%s" % [round(x, 4) for x in ref_nll[:6].tolist()])
    assert diff <= tol, "tree attention mismatch: %.3e > %.0e" % (diff, tol)

    # backward through the packed forward only: gradient must reach the weights
    tree.train()
    out = tree(**fwd).logits[0].float()
    lp = out.log_softmax(-1)
    loss = -lp[ti].gather(1, lab[ti][:, None]).mean()
    loss.backward()
    g = tree.model.layers[0].self_attn.q_proj.weight.grad
    assert g is not None and torch.isfinite(g).all(), "bad grad"
    print("   backward ok: loss=%.4f grad_norm=%.4f" % (loss.item(), g.norm().item()), flush=True)


if __name__ == "__main__":
    run(torch.float32, "cpu", 2e-5)
    if torch.cuda.is_available():
        run(torch.bfloat16, "cuda", 1e-2)
    print("TREE-ATTENTION TEST PASSED", flush=True)
