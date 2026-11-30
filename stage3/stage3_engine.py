"""Shared Stage 3 engine for Gemma-3-4B + lora16c (PREREG_STAGE3 v2).

Provides:
  - Position-masked & layer/module-selective LoRA controller (hook on lora_B["default"]).
  - Exact span splitter (card, hist, user, hdr) with exhaustive disjoint assertions.
  - Step-out logit readout Delta(x), Delta_S2(x), p(Okay), p("("), p(<unused0>), p_other.
  - Direct logit attribution per layer (o_proj & down_proj LoRA writes projected onto W_U).
  - Residual-stream landmark patcher (band-level and single-layer).
  - Layer-selective explicit-4D-mask attention knockout controller (verified by Gate G3(iii)).
"""
import collections
import math
import re
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LAYER_RE = re.compile(r"\.layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+_proj)$")
ATTN_MODS = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_MODS = {"gate_proj", "up_proj", "down_proj"}
QK_MODS = {"q_proj", "k_proj"}
VO_MODS = {"v_proj", "o_proj"}
ALL_MODS = ATTN_MODS | MLP_MODS
BANDS = [(0, 5), (6, 11), (12, 17), (18, 23), (24, 29), (30, 33)]


class LoRAMaskController:
    """Multiply every lora_B['default'] output by a per-layer, per-module, per-position mask.
    Supports prefill (T > 1) via `prefill_mask` [B, T, 1] and incremental generation (T == 1)
    via `gen_mask` (float 0.0/1.0 or callable(gen_step) -> float) for exact token-0 latch tests!
    """
    def __init__(self, peft_model, n_layers=34):
        self.n_layers = n_layers
        self.active_layers = set(range(n_layers))
        self.active_mods = set(ALL_MODS)
        self.prefill_mask = None  # Tensor [B, T, 1] or None (all 1s)
        self.gen_mask = 1.0       # float or callable(step_idx) -> float
        self.gen_step = 0         # incremented after layer n_layers-1 down_proj during T==1
        self.enabled = True
        self.handles = []
        self.lora_modules = []    # list of (layer_idx, mod_type, lora_B_mod, parent_mod)

        for name, mod in peft_model.named_modules():
            m = LAYER_RE.search(name)
            if m and hasattr(mod, "lora_B") and "default" in mod.lora_B:
                l_idx = int(m.group(1))
                m_type = m.group(2)
                lb = mod.lora_B["default"]
                self.lora_modules.append((l_idx, m_type, lb, mod))
                h = lb.register_forward_hook(self._make_hook(l_idx, m_type))
                self.handles.append(h)
        assert len(self.lora_modules) == n_layers * 7, f"Expected {n_layers*7} LoRA modules, found {len(self.lora_modules)}"

    def _make_hook(self, l_idx, m_type):
        def hook(mod, inp, out):
            if not self.enabled:
                return out
            if l_idx not in self.active_layers or m_type not in self.active_mods:
                return torch.zeros_like(out)
            T = out.shape[1]
            if T > 1:
                if self.prefill_mask is None:
                    return out
                return out * self.prefill_mask.to(device=out.device, dtype=out.dtype)
            else:
                # Autoregressive step T == 1
                gm = self.gen_mask(self.gen_step) if callable(self.gen_mask) else self.gen_mask
                if l_idx == self.n_layers - 1 and m_type == "down_proj":
                    self.gen_step += 1
                if gm == 1.0:
                    return out
                if gm == 0.0:
                    return torch.zeros_like(out)
                return out * gm
        return hook

    def reset(self):
        self.active_layers = set(range(self.n_layers))
        self.active_mods = set(ALL_MODS)
        self.prefill_mask = None
        self.gen_mask = 1.0
        self.gen_step = 0
        self.enabled = True

    def set_full(self):
        self.reset()

    def set_base(self):
        self.reset()
        self.active_layers = set()

    def set_config(self, layers=None, mods=None, prefill_mask=None, gen_mask=1.0):
        self.reset()
        if layers is not None:
            self.active_layers = set(layers)
        if mods is not None:
            self.active_mods = set(mods)
        self.prefill_mask = prefill_mask
        self.gen_mask = gen_mask
        self.gen_step = 0


def render_prompt(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def find_spans(tok, msgs):
    """Return exact token IDs and disjoint exhaustive span indices (card, hist, user, hdr).
    Asserts add_special_tokens=False (no double <bos>), len(hdr)==5, and exact partition of [0, T).
    """
    text = render_prompt(tok, msgs)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    T = len(ids)
    # Locate card (msgs[0] system) and final user content (msgs[-1])
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    card_txt = msgs[0]["content"].strip()
    user_txt = msgs[-1]["content"].strip()

    c_start = text.find(card_txt)
    assert c_start >= 0, "card text not found in rendered prompt"
    c_end = c_start + len(card_txt)

    u_start = text.rfind(user_txt)
    assert u_start > c_end, "final user text not found after card"
    u_end = u_start + len(user_txt)

    def tok_containing(ch):
        for t in range(T):
            a, b = offs[t]
            if a <= ch < max(b, a + 1):
                return t
        raise ValueError(f"char {ch} not found in offsets (len={len(text)})")

    card_end_tok = tok_containing(c_end - 1) + 1       # exclusive
    user_start_tok = tok_containing(u_start)           # inclusive
    user_end_tok = tok_containing(u_end - 1) + 1       # exclusive
    hdr_toks = list(range(user_end_tok, T))
    assert len(hdr_toks) == 5, f"Expected 5 header tokens, got {len(hdr_toks)}: {tok.convert_ids_to_tokens(ids[user_end_tok:])}"
    card_toks = list(range(0, card_end_tok))
    hist_toks = list(range(card_end_tok, user_start_tok))
    user_toks = list(range(user_start_tok, user_end_tok))
    assert len(card_toks) + len(hist_toks) + len(user_toks) + len(hdr_toks) == T
    assert card_toks + hist_toks + user_toks + hdr_toks == list(range(T))
    return dict(
        text=text,
        input_ids=ids,
        offsets=offs,
        T=T,
        u_start=u_start,
        u_end=u_end,
        card=card_toks,
        hist=hist_toks,
        user=user_toks,
        hdr=hdr_toks,
    )


def span_mask(spans, active_span_names, T=None):
    """Build float32 [1, T, 1] mask with 1.0 on positions in active_span_names."""
    T = T or spans["T"]
    m = torch.zeros((1, T, 1), dtype=torch.float32)
    for name in active_span_names:
        for pos in spans[name]:
            m[0, pos, 0] = 1.0
    return m


def compute_readout(logits_1d, token_sets):
    """Given float32 [V] logits at the last prompt token, compute Delta, Delta_S2, and auxiliary probs."""
    z = logits_1d.float()
    log_probs = F.log_softmax(z, dim=-1)
    t_out = token_sets["T_OUT_ids"]
    t_in = token_sets["T_IN_ids"]
    lp_out = float(torch.logsumexp(log_probs[t_out], dim=0))
    lp_in = float(torch.logsumexp(log_probs[t_in], dim=0))
    p_out = min(1.0 - 1e-12, max(1e-12, math.exp(lp_out)))
    p_in = min(1.0 - 1e-12, max(1e-12, math.exp(lp_in)))
    delta = lp_out - lp_in
    delta_s2 = math.log(p_out) - math.log(1.0 - p_out)
    aux = {}
    for k, tid in token_sets["aux_ids"].items():
        aux[f"p_{k}"] = float(math.exp(float(log_probs[tid]))) if tid >= 0 else 0.0
    aux_sum = sum(aux.values())
    p_other = max(0.0, 1.0 - p_out - p_in - aux_sum)
    top1 = int(torch.argmax(z).item())
    return dict(
        delta=delta,
        delta_s2=delta_s2,
        p_out=p_out,
        p_in=p_in,
        p_other=p_other,
        top1_id=top1,
        **aux,
    )


def load_gemma_lora(lora_path="/content/ref/lora16c", attn_impl=None, dtype=torch.bfloat16):
    from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
    from peft import PeftModel
    mid = "unsloth/gemma-3-4b-it"
    tok = AutoTokenizer.from_pretrained(mid)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype=dtype, device_map="cuda")
    if attn_impl is not None:
        kw["attn_implementation"] = attn_impl
    base = Gemma3ForConditionalGeneration.from_pretrained(mid, **kw).eval()
    model = PeftModel.from_pretrained(base, lora_path).eval()
    cfg = model.base_model.config.text_config
    layers = model.base_model.model.model.language_model.layers
    assert len(layers) == cfg.num_hidden_layers == 34
    ctrl = LoRAMaskController(model, n_layers=34)
    return model, tok, layers, ctrl, cfg


@torch.no_grad()
def forward_readouts(model, tok, ctrl, items_spans, token_sets, mask_fn=None, layers_on=None, mods_on=None, bs=32, equal_len_only=True, dtype_f32=False):
    """Run forward passes and compute Delta readouts.
    If equal_len_only=True (zero padding!), groups items by exact token length T.
    `mask_fn(sp)` returns a [1, T, 1] mask tensor for item span dict `sp` (or None for full 1s).
    """
    n = len(items_spans)
    out = [None] * n
    if equal_len_only:
        by_len = collections.defaultdict(list)
        for i, sp in enumerate(items_spans):
            by_len[sp["T"]].append(i)
        batches = [idxs[s:s + bs] for _, idxs in sorted(by_len.items()) for s in range(0, len(idxs), bs)]
    else:
        order = sorted(range(n), key=lambda i: items_spans[i]["T"])
        batches = [order[s:s + bs] for s in range(0, len(order), bs)]

    for idxs in batches:
        if equal_len_only:
            ids_t = torch.tensor([items_spans[i]["input_ids"] for i in idxs], dtype=torch.long, device="cuda")
            attn_m = torch.ones_like(ids_t)
            if mask_fn is not None:
                pm = torch.cat([mask_fn(items_spans[i]) for i in idxs], dim=0)
            else:
                pm = None
        else:
            # Left-padded batch
            max_t = max(items_spans[i]["T"] for i in idxs)
            pad_id = tok.pad_token_id
            ids_list, am_list, pm_list = [], [], []
            for i in idxs:
                sp = items_spans[i]
                pad_n = max_t - sp["T"]
                ids_list.append([pad_id] * pad_n + sp["input_ids"])
                am_list.append([0] * pad_n + [1] * sp["T"])
                if mask_fn is not None:
                    m_i = mask_fn(sp)
                    if pad_n > 0:
                        m_i = torch.cat([torch.zeros((1, pad_n, 1)), m_i], dim=1)
                    pm_list.append(m_i)
            ids_t = torch.tensor(ids_list, dtype=torch.long, device="cuda")
            attn_m = torch.tensor(am_list, dtype=torch.long, device="cuda")
            pm = torch.cat(pm_list, dim=0) if mask_fn is not None else None

        ctrl.set_config(layers=layers_on, mods=mods_on, prefill_mask=pm, gen_mask=1.0)
        logits = model(input_ids=ids_t, attention_mask=attn_m, logits_to_keep=1).logits[:, -1, :]
        for k, i in enumerate(idxs):
            out[i] = compute_readout(logits[k], token_sets)
    ctrl.reset()
    return out


class AttentionKnockoutController:
    """Layer-selective attention knockout for Gemma-3 eager attention.
    Pre-hook on each layer's `self_attn` adds -1e9 (finfo.min) to `attention_mask[:, :, q, k]`
    for specified (query_indices, key_indices) on specified `knockout_layers`.
    """
    def __init__(self, layers):
        self.layers = layers
        self.knockout_layers = set()
        self.q_idx = []
        self.k_idx = []
        self.handles = []
        for l_idx, layer in enumerate(layers):
            h = layer.self_attn.register_forward_pre_hook(self._make_pre_hook(l_idx), with_kwargs=True)
            self.handles.append(h)

    def _make_pre_hook(self, l_idx):
        def pre_hook(mod, args, kwargs):
            if l_idx not in self.knockout_layers or not self.q_idx or not self.k_idx:
                return args, kwargs
            am = kwargs.get("attention_mask")
            if am is None:
                return args, kwargs
            # Clone to avoid mutating shared causal mask across layers!
            am2 = am.clone()
            min_val = torch.finfo(am2.dtype).min
            q_t = torch.tensor(self.q_idx, device=am2.device, dtype=torch.long)
            k_t = torch.tensor(self.k_idx, device=am2.device, dtype=torch.long)
            # am2 shape: [B, 1, Q, K]
            am2[:, :, q_t[:, None], k_t[None, :]] = min_val
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = am2
            return args, kwargs
        return pre_hook

    def set_knockout(self, layers, q_idx, k_idx):
        self.knockout_layers = set(layers)
        self.q_idx = list(q_idx)
        self.k_idx = list(k_idx)

    def clear(self):
        self.knockout_layers = set()
        self.q_idx = []
        self.k_idx = []

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
