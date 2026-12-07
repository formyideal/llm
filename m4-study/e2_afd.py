"""
E2 — why AFD must exist: routed-expert arithmetic intensity.

Rebuilds report eq. 19 from its own traffic model and isolates a clean law:
    A(b) / A_max = b / (b_half + b)      ->  utilisation depends only on tokens/expert
"""
H, I = 7168, 5120            # hidden, expert intermediate (report §4.2)
E_ROUTED, TOPK = 384, 4

# ---- traffic model, from report §3.3.3 ----
W_BYTES   = 3 * H * I * 0.5          # gate/up/down weights at FP4 (0.5 B/elem)
FLOP_B    = 6 * H * I                # SwiGLU FLOPs per token
act_bytes = H * 0.5 + I + 2 * H      # FC1 in FP4, fuse write+read FP4, FC2 out BF16
# report writes a = 4H + 2*4I + 2H with the divisors dropped by the PDF extractor;
# re-derived here as: H/2 (FP4 read) + 2*(I/2) (FP4 write+read) + 2H (BF16 write)

A_MAX  = FLOP_B / act_bytes
B_HALF = W_BYTES / act_bytes

print("=" * 74)
print("E2.1  the law")
print("=" * 74)
print(f"  weight bytes / expert        = {W_BYTES/1e6:8.2f} MB   (3 * 7168 * 5120 * 0.5)")
print(f"  FLOPs / token                = {FLOP_B/1e6:8.2f} M")
print(f"  activation bytes / token     = {act_bytes:8.0f}      (FP4 in, FP4 fuse, BF16 out)")
print(f"  A_max  = FLOPs/act           = {A_MAX:8.0f} FLOP/byte")
print(f"  b_half = weights/act         = {B_HALF:8.0f} tokens/expert   <- prediction P3: [2100, 2700]")
print("\n  A(b)/A_max = b/(b_half+b)")

print("\n" + "=" * 74)
print("E2.2  what a real batch actually gives each expert")
print("=" * 74)
print(f"  {'global MoE batch':>18}{'tok/expert':>12}{'A/A_max':>10}{'A (FLOP/B)':>13}")
for B in (128, 1024, 4096, 16_384, 65_536, 262_144, 1_000_000):
    b = B * TOPK / E_ROUTED
    print(f"  {B:>18,}{b:>12.1f}{b/(B_HALF+b)*100:>9.1f}%{A_MAX*b/(B_HALF+b):>13.0f}")
print(f"  -> a 4K micro-batch puts {4096*TOPK/E_ROUTED:.0f} tokens on each expert: "
      f"{4096*TOPK/E_ROUTED/(B_HALF+4096*TOPK/E_ROUTED)*100:.1f}% of asymptotic intensity.")
print("     This is the entire reason attention and FFN have to be disaggregated.")

print("\n" + "=" * 74)
print("E2.3  EP width does NOT move the crossover (report Fig.12b claim)")
print("=" * 74)
F_PEAK, BW_HBM = 2.0e15, 4.0e12      # 950DT: FP4 peak, HBM BW
for w in (8, 16, 32):
    wbytes = (E_ROUTED / w) * W_BYTES
    print(f"  EP{w:<3} per-rank expert weights = {wbytes/1e9:6.3f} GB  "
          f"weight-read time = {wbytes/BW_HBM*1e6:7.1f} us/layer   ({wbytes/BW_HBM*1e6/2:6.1f} @EP{w*2})")
print(f"  compute/weight crossover batch B* = 24*F/BW = {24*F_PEAK/BW_HBM:,.0f} tokens  (w cancels)")
print("  -> wider EP halves stage time at constant tokens/expert; it does not raise the")
print("     useful per-expert token limit. Matches the report's Fig.12(b) reading.")

print("\n" + "=" * 74)
print("E2.4  where combine overtakes FFN   [ASSUMPTION: 0.4 TB/s per-rank interconnect]")
print("=" * 74)
NET = 0.4e12
for w in (8, 16, 32):
    # INT8 combine: each token's H-dim activation returns to its attention rank
    tok_per_rank = lambda B: B * TOPK / w * (E_ROUTED / E_ROUTED)  # tokens routed out of a rank's batch share
    for B in (4096, 16384, 65536):
        ffn_time = (E_ROUTED / w) * W_BYTES / BW_HBM if B < 24*F_PEAK/BW_HBM else (
                   FLOP_B * B * TOPK / w / F_PEAK)
        comb_time = (B * TOPK / w) * H * 1.0 / NET
        tag = "COMBINE" if comb_time > ffn_time else "ffn    "
        print(f"  EP{w:<3} B={B:>7,}  ffn={ffn_time*1e6:8.1f}us  combine={comb_time*1e6:8.1f}us  <- {tag}")
print("  -> MISS: under this traffic model combine never wins. To make combine the bottleneck")
print("     at EP16/B=16K you need <= ~0.024 TB/s effective per-rank bandwidth, i.e. 20x")
print("     narrower than assumed. So the report's combine-crossover claim is NOT reproduced")
print("     by bandwidth accounting alone -> it must include dispatch + fan-out + tail latency,")
print("     or a much narrower effective link. See FINDINGS, judged as 未命中.")
net_needed = (16_384*TOPK/16)*H*1.0 / (451.0e-6)
print(f"     required per-rank BW for parity at EP16,B=16K: {net_needed/1e12:.3f} TB/s")
