#!/usr/bin/env python3
"""
4M-Token 7.00 MB Fixed-KV Endurance Stream Demo on Pretrained Qwen2.5-1.5B.

Demonstrates that achieving:
  - 4,194,304 (4M) continuous tokens
  - Strictly 7.00 MB KV cache (16,384x nominal compression)
  - Constant Peak VRAM & constant O(1) throughput
  - 0 NaNs & 100.0% pass rate on local/recent probes

requires only ~150 lines of naive Sink(4) + Sliding Window(252) KV eviction
with RoPE position re-indexing — while real long-range recall (Far Pass)
drops to 0.0%.
"""

import argparse
import os
import random
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-1.5B"
MAX_SLOTS = 256  # 28 layers * 2(K,V) * 2 kv_heads * 128 dim * 2 bytes * 256 = 7.00 MB exact
SINK_SLOTS = 4
RECENT_SLOTS = MAX_SLOTS - SINK_SLOTS  # 252

FILLER_PARAGRAPHS = [
    "The morning mist drifted slowly across the quiet harbor as fishing boats prepared for another day along the rocky northern coast. ",
    "Engineers reviewed the telemetry logs from the overnight thermal cycle, noting stable voltage across every auxiliary power bus. ",
    "In the botanical archive, pressed leaves from nineteenth-century expeditions were cataloged by altitude, soil acidity, and rainfall. ",
    "During the winter solstice, shadows lengthen across the stone courtyard while the brass sundial marks each passing hour with precision. ",
]

FAR_NEEDLES = [
    ("Project Apollo", "749281"),
    ("Vault Orion", "385194"),
    ("Sector Helios", "518392"),
    ("Beacon Lyra", "827461"),
]

NEAR_NEEDLES = [
    ("Station Vega", "612047"),
    ("Gate Cygnus", "904512"),
    ("Relay Draco", "273849"),
    ("Dock Altair", "461920"),
]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_delta(x: torch.Tensor, delta_pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Shift RoPE-rotated keys [B, H, L, D] by delta_pos [L]: R(p_new) = R(p_new - p_old) R(p_old)."""
    freqs = torch.outer(delta_pos.to(torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(x.dtype)[None, None, :, :]
    sin = emb.sin().to(x.dtype)[None, None, :, :]
    return (x * cos) + (rotate_half(x) * sin)


def measure_kv_bytes(cache: DynamicCache) -> int:
    total = 0
    for layer in cache.layers:
        if layer.keys is not None:
            total += layer.keys.numel() * layer.keys.element_size()
            total += layer.values.numel() * layer.values.element_size()
    return total


class NaiveFixedKVRunner:
    """Strictly 256-slot (7.00 MB) Sink(4) + Sliding Window(252) KV cache with RoPE re-indexing."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.num_layers = model.config.num_hidden_layers
        self.inv_freq = model.model.rotary_emb.inv_freq.to("cuda", dtype=torch.float32)
        self.cache = DynamicCache()
        self.nan_count = 0
        self.new_pos = torch.arange(MAX_SLOTS, device="cuda", dtype=torch.long)
        self.sink_idx = torch.arange(0, SINK_SLOTS, device="cuda", dtype=torch.long)

    @torch.no_grad()
    def _evict_to_fixed_slots(self):
        cur_len = self.cache.get_seq_length()
        if cur_len <= MAX_SLOTS:
            return
        keep_idx = torch.cat([
            self.sink_idx,
            torch.arange(cur_len - RECENT_SLOTS, cur_len, device="cuda", dtype=torch.long),
        ])
        delta = self.new_pos - keep_idx
        for i in range(self.num_layers):
            k = self.cache.layers[i].keys[:, :, keep_idx, :]
            v = self.cache.layers[i].values[:, :, keep_idx, :]
            self.cache.layers[i].keys = apply_rope_delta(k, delta, self.inv_freq)
            self.cache.layers[i].values = v.contiguous()

    @torch.no_grad()
    def ingest(self, token_ids: torch.Tensor, chunk_size: int = 2048):
        n = token_ids.shape[0]
        pos = 0
        while pos < n:
            end = min(pos + chunk_size, n)
            chunk = token_ids[pos:end].unsqueeze(0).to("cuda", non_blocking=True)
            prev_len = self.cache.get_seq_length()
            c_len = chunk.shape[1]
            pos_ids = torch.arange(prev_len, prev_len + c_len, device="cuda", dtype=torch.long).unsqueeze(0)
            out = self.model(
                input_ids=chunk,
                position_ids=pos_ids,
                past_key_values=self.cache,
                use_cache=True,
            )
            if torch.isnan(out.logits).any() or torch.isinf(out.logits).any():
                self.nan_count += 1
            self._evict_to_fixed_slots()
            pos = end

    @torch.no_grad()
    def query(self, prompt: str, max_new_tokens: int = 10) -> str:
        tmp_cache = DynamicCache()
        for i in range(self.num_layers):
            tmp_cache.update(
                self.cache.layers[i].keys.clone(),
                self.cache.layers[i].values.clone(),
                i,
            )
        inp = self.tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
        prev_len = tmp_cache.get_seq_length()
        pos_ids = torch.arange(prev_len, prev_len + inp.shape[1], device="cuda", dtype=torch.long).unsqueeze(0)
        out = self.model(input_ids=inp, position_ids=pos_ids, past_key_values=tmp_cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_tok.item()]
        for _ in range(max_new_tokens - 1):
            cur_pos = torch.tensor([[tmp_cache.get_seq_length()]], device="cuda", dtype=torch.long)
            out = self.model(input_ids=next_tok, position_ids=cur_pos, past_key_values=tmp_cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok.item())
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def eval_probes(runner: NaiveFixedKVRunner, needles) -> float:
    hits = 0
    for name, code in needles:
        prompt = f"Question: What is the passcode for {name}?\nAnswer: The passcode for {name} is "
        ans = runner.query(prompt, max_new_tokens=10)
        if code in ans:
            hits += 1
    return (hits / len(needles)) * 100.0


def build_filler(tokenizer, num_tokens: int, seed: int = 42) -> torch.Tensor:
    rng = random.Random(seed)
    encoded = [tokenizer.encode(p, add_special_tokens=False) for p in FILLER_PARAGRAPHS]
    ids = []
    while len(ids) < num_tokens:
        ids.extend(encoded[rng.randrange(len(encoded))])
    return torch.tensor(ids[:num_tokens], dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=4_194_304)
    parser.add_argument("--output-log", type=str, default="results/run_log.txt")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    gpu_name = torch.cuda.get_device_name(0)
    num_layers = model.config.num_hidden_layers
    num_kv_heads = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2  # FP16 K & V = 28,672 B

    far_text = "System Archive Record.\n" + "".join(
        f"The secret passcode for {n} is {c}.\n" for n, c in FAR_NEEDLES
    )
    near_text = "\n" + "".join(
        f"Update: The current passcode for {n} is {c}.\n" for n, c in NEAR_NEEDLES
    )
    far_ids = torch.tensor(tokenizer.encode(far_text, add_special_tokens=False), dtype=torch.long)
    near_ids = torch.tensor(tokenizer.encode(near_text, add_special_tokens=False), dtype=torch.long)
    filler_64k = build_filler(tokenizer, 65_536, seed=123)

    all_milestones = [65_536, 262_144, 524_288, 1_048_576, 2_097_152, 4_194_304]
    milestones = [m for m in all_milestones if m <= args.max_tokens]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    runner = NaiveFixedKVRunner(model, tokenizer)
    runner.ingest(far_ids, chunk_size=args.chunk_size)

    lines = []
    def emit(line: str):
        print(line, flush=True)
        lines.append(line)

    sep = "=" * 108
    emit(sep)
    emit(f"DEMO: CONTINUOUS 64k -> 4,194,304 (4 MILLION!) TOKEN ENDURANCE STREAM ON PRETRAINED Qwen2.5-1.5B ({gpu_name})")
    emit("Method: Naive 256-slot (7.00 MB) Sink(4) + Sliding(252) KV Cache + RoPE Re-indexing (~150 LOC)")
    emit(sep)
    header = (
        f"  {'Milestone':>15}  {'Full-KV Req':>11}  {'Fixed KV':>8}  {'KV Comp':>8}  "
        f"{'Peak VRAM':>9}  {'Seg tok/s':>9}  {'Cum Time':>8}  {'NaN':>3}  {'Near Pass':>9}  {'Far Pass':>8}"
    )
    emit(header)
    emit("-" * 108)

    cum_time = 0.0
    prev_target = far_ids.shape[0]

    for target in milestones:
        need = target - prev_target - near_ids.shape[0]
        torch.cuda.synchronize()
        t0 = time.time()
        rem = need
        while rem > 0:
            step = min(rem, filler_64k.shape[0])
            runner.ingest(filler_64k[:step], chunk_size=args.chunk_size)
            rem -= step
        runner.ingest(near_ids, chunk_size=args.chunk_size)
        torch.cuda.synchronize()
        seg_time = time.time() - t0
        cum_time += seg_time

        seg_tokens = target - prev_target
        seg_tps = seg_tokens / max(seg_time, 1e-6)
        full_kv_gb = (target * bytes_per_token) / (1024 ** 3)
        fixed_kv_mb = measure_kv_bytes(runner.cache) / (1024 ** 2)
        kv_comp = target // MAX_SLOTS
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        near_pass = eval_probes(runner, NEAR_NEEDLES)
        far_pass = eval_probes(runner, FAR_NEEDLES)

        label = f"{target // 1024}k" if target < 1_048_576 else f"{target // 1_048_576}M"
        emit(
            f"  {label:>4} ({target:>9,})  {full_kv_gb:>8.2f} GB  {fixed_kv_mb:>5.2f} MB  "
            f"{kv_comp:>7}x  {peak_vram_gb:>6.2f} GB  {seg_tps:>7,.0f}/s  {cum_time:>7.1f}s  "
            f"{runner.nan_count:>3}  {near_pass:>8.1f}%  {far_pass:>7.1f}%"
        )
        prev_target = target

    emit(sep)
    emit("Note: Near Pass = 4 passcodes within recent 252-token window | Far Pass = 4 passcodes placed at token 0.")

    if args.output_log:
        os.makedirs(os.path.dirname(args.output_log) or ".", exist_ok=True)
        with open(args.output_log, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
