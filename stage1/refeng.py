"""Engine for the referent programme (adapted from Alignment/v17/eng17.py, same hooks and batching idea).

Engine(key, lora=None): render(messages) -> prompt text; positions(text, user, boundary) -> negative token offsets
for named positions; readout(texts, offsets, layers) -> {(layer, pos): float16 array [N, d]}; generate(texts, greedy).
"""
import time
import numpy as np
import torch, torch.nn as nn

MODELS = {"gemma": "unsloth/gemma-3-4b-it", "qwen": "Qwen/Qwen3-4B", "llama": "unsloth/Llama-3.1-8B-Instruct",
          "gemma12": "unsloth/gemma-3-12b-it", "tiny": "unsloth/gemma-3-270m-it"}


class Engine:
    def __init__(self, key, lora=None, batch=64, device="cuda"):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        t0 = time.time(); self.key, self.batch, self.device = key, batch, device
        mid = MODELS[key]; self.mid = mid
        self.tok = AutoTokenizer.from_pretrained(mid)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        if key in ("gemma", "gemma12"):
            from transformers import Gemma3ForConditionalGeneration as C
        else:
            C = AutoModelForCausalLM
        self.model = C.from_pretrained(mid, dtype=dtype, device_map=device).eval()
        if lora:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, lora).eval()
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            v = self.tok.get_vocab()
            self.tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in v else self.tok.eos_token
        cfg = self.model.config
        cfg = getattr(cfg, "text_config", None) or getattr(getattr(cfg, "base_model", None), "text_config", None) or cfg
        self.n_layers, self.d = cfg.num_hidden_layers, cfg.hidden_size
        self.layers = next(m for n, m in self.model.named_modules()
                           if isinstance(m, nn.ModuleList) and len(m) == self.n_layers and n.endswith("layers") and "vision" not in n)
        self.want = None
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._hook(i))
        print(f"{mid}{' + ' + lora if lora else ''} ready in {time.time() - t0:.0f}s: {self.n_layers} layers, d={self.d}", flush=True)

    def _hook(self, i):
        def hook(mod, inp, out):
            if self.want is None or i not in self.cap:
                return None
            h = out[0] if isinstance(out, tuple) else out
            if h.shape[1] <= 1:
                return None
            for k, offs in enumerate(self.want):
                for name, o in offs.items():
                    self.cap[i][name][k] = h[k, h.shape[1] - o].float().cpu()
            return None
        return hook

    def render(self, msgs):
        kw = {"enable_thinking": False} if self.key == "qwen" else {}
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def positions(self, text, user, boundary=None):
        """Negative offsets (1 = last token) of: ue = last token of the final user content, ts = last prompt token,
        bd = last token before the boundary between the two reports (S4)."""
        u = user.strip(); j = text.rfind(u)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        n = len(enc.input_ids); offs = enc.offset_mapping
        def tok_at(ch):  # index of the token that contains character ch
            for t in range(n - 1, -1, -1):
                if offs[t][0] <= ch < max(offs[t][1], offs[t][0] + 1):
                    return t
            raise ValueError(ch)
        out = {"ts": 1}
        if j < 0:
            raise ValueError("user text not found in rendered prompt")
        out["ue"] = n - tok_at(j + len(u) - 1)
        if boundary is not None:
            # In frozen items.jsonl, boundary = len(clause1) + 1 (the space before clause 2); step back to last non-space char of clause 1
            b = boundary - 1
            while b > 0 and u[b].isspace():
                b -= 1
            out["bd"] = n - tok_at(j + b)
        return out

    def _batches(self, n_items, lens):
        order = sorted(range(n_items), key=lambda i: lens[i])
        for s in range(0, len(order), self.batch):
            yield order[s:s + self.batch]

    @torch.no_grad()
    def readout(self, texts, offsets, layers):
        """offsets: list of {pos_name: negative offset}; returns {(layer, pos): np.float16 [N, d]} (NaN where absent)."""
        names = sorted({k for o in offsets for k in o})
        res = {(l, p): np.full((len(texts), self.d), np.nan, dtype=np.float16) for l in layers for p in names}
        lens = [len(t) for t in texts]; t0 = time.time()
        for b, idx in enumerate(self._batches(len(texts), lens)):
            self.want = [offsets[i] for i in idx]
            self.cap = {l: {p: [None] * len(idx) for p in names} for l in layers}
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            self.model(**enc, logits_to_keep=1)
            for l in layers:
                for p in names:
                    for k, i in enumerate(idx):
                        v = self.cap[l][p][k]
                        if v is not None:
                            res[(l, p)][i] = np.clip(v.numpy(), -65500.0, 65500.0).astype(np.float16)
            if b % 20 == 0:
                print(f"  readout batch {b}: {min(len(texts), (b + 1) * self.batch)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
        self.want, self.cap = None, None
        return res

    @torch.no_grad()
    def generate(self, texts, max_new=200, greedy=True, seed=0, keys=None, on_batch=None):
        """Generate replies in length-sorted batches (optionally grouped by `keys` so long plain replies don't pad short IC batches).
        If `on_batch(indices, replies, tok_lens)` is provided, calls it after every batch for crash-safe streaming."""
        torch.manual_seed(seed); out = [None] * len(texts); t0 = time.time()
        lens = [len(t) for t in texts]
        if keys is None:
            order = sorted(range(len(texts)), key=lambda i: lens[i])
        else:
            order = sorted(range(len(texts)), key=lambda i: (keys[i], lens[i]))
        batches = [order[s:s + self.batch] for s in range(0, len(order), self.batch)]
        done = 0
        for b, idx in enumerate(batches):
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=0.7, top_p=0.95)
            g = self.model.generate(**enc, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **kw)
            g = g[:, enc["input_ids"].shape[1]:]
            b_reps, b_lens = [], []
            for k, i in enumerate(idx):
                rep = self.tok.decode(g[k], skip_special_tokens=True).strip()
                out[i] = rep
                b_reps.append(rep)
                b_lens.append(len(self.tok.encode(rep, add_special_tokens=False)))
            if on_batch is not None:
                on_batch(idx, b_reps, b_lens)
            done += len(idx)
            if b % 5 == 0 or done == len(texts):
                print(f"  generate batch {b}/{len(batches)}: {done}/{len(texts)} ({done / max(1, time.time() - t0) * 60:.0f}/min)", flush=True)
        print(f"  {len(texts)} replies in {time.time() - t0:.0f}s", flush=True)
        return out
