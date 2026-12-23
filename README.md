# 4M Tokens in 7.00 MB KV Cache — Reproducible Sanity-Check Demo

![4M-token 7.00 MB KV Cache Benchmark Screenshot](assets/benchmark_4m_screenshot.png)

## Why This Repo Exists

Viral terminal screenshots claiming **"4,194,304 (4M) tokens in 7.00 MB KV cache (16,384x compression), constant VRAM, 4,200+ tok/s, 0 NaNs, 100% Pass"** on pretrained `Qwen2.5-1.5B` look dramatic — but **every single one of those numbers is trivially reproducible in ~150 lines of naive Sink(4) + Sliding Window(252) KV eviction with RoPE position re-indexing**, even on a free-tier Google Colab Tesla T4.

### The Simple Math Behind `7.00 MB`

For `Qwen/Qwen2.5-1.5B` (28 layers, 2 KV heads, `head_dim = 128`, FP16 = 2 bytes):

$$\text{KV per token} = 2\text{ (K,V)} \times 28 \times 2 \times 128 \times 2\text{ B} = 28{,}672\text{ B} = 28\text{ KB}$$

- **4,194,304 tokens (Full KV)**: $4{,}194{,}304 \times 28\text{ KB} = 112.00\text{ GB}$
- **256 fixed slots**: $256 \times 28\text{ KB} = 7.00\text{ MB}$
- **Nominal "compression ratio"**: $4{,}194{,}304 / 256 = 16{,}384\times$

Keeping only 256 KV slots guarantees constant VRAM and constant $O(1)$ per-token throughput regardless of stream length. Re-indexing RoPE positions (`0..255`) prevents numerical blow-up (`NaN = 0`).

**The hard part is never shrinking the KV cache to 7.00 MB — it is retaining long-range information while doing so.**

---

## Verified Results (Google Colab Tesla T4, 15.64 GB VRAM)

Raw output from [`results/run_log.txt`](results/run_log.txt):

```text
============================================================================================================
DEMO: CONTINUOUS 64k -> 4,194,304 (4 MILLION!) TOKEN ENDURANCE STREAM ON PRETRAINED Qwen2.5-1.5B (Tesla T4)
Method: Naive 256-slot (7.00 MB) Sink(4) + Sliding(252) KV Cache + RoPE Re-indexing (~150 LOC)
============================================================================================================
        Milestone  Full-KV Req  Fixed KV   KV Comp  Peak VRAM  Seg tok/s  Cum Time  NaN  Near Pass  Far Pass
------------------------------------------------------------------------------------------------------------
   64k (   65,536)      1.75 GB   7.00 MB      256x    4.40 GB    5,171/s     12.7s    0     100.0%      0.0%
  256k (  262,144)      7.00 GB   7.00 MB     1024x    4.40 GB    4,980/s     52.1s    0     100.0%      0.0%
  512k (  524,288)     14.00 GB   7.00 MB     2048x    4.40 GB    4,324/s    112.8s    0     100.0%      0.0%
    1M (1,048,576)     28.00 GB   7.00 MB     4096x    4.40 GB    4,246/s    236.3s    0     100.0%      0.0%
    2M (2,097,152)     56.00 GB   7.00 MB     8192x    4.40 GB    4,224/s    484.5s    0     100.0%      0.0%
    4M (4,194,304)    112.00 GB   7.00 MB    16384x    4.40 GB    4,243/s    978.8s    0     100.0%      0.0%
============================================================================================================
Note: Near Pass = 4 passcodes within recent 252-token window | Far Pass = 4 passcodes placed at token 0.
```

- **`Near Pass` (100.0%)**: 4 passcodes inside the active 252-token window — trivially passes at 4M tokens.
- **`Far Pass` (0.0%)**: 4 passcodes placed at token 0 — completely evicted once the stream moves past 256 tokens.

### Takeaway: What to Check Before Believing a Long-Context Screenshot
1. **What does "Pass" actually evaluate?** Without standardized benchmarks (e.g., RULER, Multi-Needle, Two-Hop Contradiction) and published eval harnesses, a `100.0%` column proves nothing.
2. **Is it lossless compression or tiered/retrieval memory?** By the pigeonhole principle, 7.00 MB cannot losslessly store 4M arbitrary tokens. Genuine multi-million-token systems rely on sparse attention + external/mmap tiered memory + transparent failure disclosures.
3. **Is the code reproducible?**

---

## Reproduce It Yourself

```bash
pip install -r requirements.txt

# Quick 64k smoke test (~15s on T4)
python benchmark_4m.py --max-tokens 65536 --output-log results/run_log.txt

# Full 4M-token endurance stream (~16 min on Colab T4)
python benchmark_4m.py --chunk-size 2048 --output-log results/run_log.txt

# Render dark-terminal PNG screenshot from the log
python render_screenshot.py --log results/run_log.txt --out assets/benchmark_4m_screenshot.png
```

---

## 日本語サマリー

「学習済み Qwen2.5-1.5B で **4M（4,194,304）トークンを KV キャッシュ 7.00 MB 固定（16,384x 圧縮）・VRAM 一定・約 4,200 tok/s・NaN 0・Pass 100%** で完走した」という端末スクショ自体は、**わずか ~150 行の単純な Sink(4) + Sliding Window(252) と RoPE 再整列**だけで、Google Colab の T4 GPU でも完全に再現できます（実測 4,243 tok/s・累計 978.8 秒）。

しかし、直近ウィンドウ内の 4 問（`Near Pass`）が **100.0%** でも、先頭に埋めた遠方の 4 問（`Far Pass`）は **0.0%** です。**キャッシュを 7.00 MB に削ること自体は簡単で、本当に難しいのは「削りながら遠方記憶・推論性能を維持すること」**であり、評価タスクの定義とコード公開なしに端末スクショの数字だけで性能を判断できないことを示すための検証リポジトリです。
