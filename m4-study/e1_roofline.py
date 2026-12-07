"""
E1 — MSA2 roofline: dense vs two-branch sparse attention.

Rebuilds the report's accounting (eq. 11-13) and solves for the crossover
sequence length where sparse stops costing more than dense.

All quantities are per (layer, query token) unless noted.
Bytes assume: shared-KV single tensor => K and V read once.
"""
import json

# ---- M4 architecture constants (report §4.2) ----
H_Q      = 128      # query heads
H_KV     = 1        # shared KV head
D_HEAD   = 256      # head dim
BLOCK    = 16       # MSA2 selection block
S        = 2048     # tokens retrieved per query = 128 blocks * 16
IDX_H    = 16       # index query heads
IDX_D    = 128      # index head dim
COMPRESS = 4        # index key pooling window
LAYERS   = 68
DENSE_L  = 4        # first N layers dense (no indexer)

KV_B_DENSE = D_HEAD * 1.0      # 8-bit shared KV, bytes per token per layer
IDX_KV_B   = IDX_D * 0.5       # FP4 index key, bytes per element

# ---- hardware (spec sheets; not measured) ----
HW = {
    "Ascend 950DT": dict(hbm_gb=144, bw_tb_s=4.0,  fp4_pf=2.0),
    "GB300":        dict(hbm_gb=288, bw_tb_s=8.0,  fp4_pf=15.0),
    "A100-80":      dict(hbm_gb=80,  bw_tb_s=2.039, fp4_pf=0.0),
    "RTX 4090":     dict(hbm_gb=24,  bw_tb_s=1.008, fp4_pf=0.0),
    "L40S":         dict(hbm_gb=48,  bw_tb_s=0.864, fp4_pf=0.0),
}


def dense(L, compress_ix=None):
    """dense causal attention, decode of one token against L cached tokens."""
    flops = 4 * H_Q * D_HEAD * L          # QK^T + AV, 2 FLOPs per MAC
    bytes_ = L * KV_B_DENSE               # read the whole shared KV vector per token
    return flops, bytes_


def sparse_main():
    flops = 4 * H_Q * D_HEAD * S
    bytes_ = S * KV_B_DENSE
    return flops, bytes_


def indexer(L, compress=COMPRESS):
    """Index branch: 16 heads, single index key head, compressed keys, no AV."""
    n_keys = L / compress
    flops = 2 * IDX_H * IDX_D * n_keys            # QK only
    bytes_ = n_keys * IDX_KV_B
    return flops, bytes_


def crossover(L_max=200_000, compress=COMPRESS, axis="flops"):
    """smallest L where sparse total <= dense, on the given axis."""
    L = 1.0
    while L < L_max:
        d = dense(L); m = sparse_main(); ix = indexer(L, compress)
        if axis == "flops":
            dv, sv = d[0], m[0] + ix[0]
        else:
            dv, sv = d[1], m[1] + ix[1]
        if sv <= dv:
            return L
        L *= 1.001
    return None


def prefill_crossover(compress=COMPRESS):
    """All L queries run at once. Solve  (index FLOPs) + L*sparse_main  <  L*dense_per_query/2 * L.
    Returns the largest L where sparse still costs more (scan for first win)."""
    L = 1.0
    while L < 300_000:
        idx_per_q = indexer(L, compress)[0]
        total_idx = idx_per_q * L                       # every query scores all blocks
        total_sparse = idx_per_q * L + sparse_main()[0] * L
        total_dense = dense(L)[0] * L / 2.0             # causal => half
        if total_sparse <= total_dense:
            return L, total_idx / total_dense
        L *= 1.001
    return None, None


def kv_capacity():
    """per-request KV footprint and what it means for concurrency."""
    for L in (24_000, 192_000, 1_000_000):
        b = L * LAYERS * KV_B_DENSE
        print(f"    L={L:>9,}  KV/request = {b/1e9:8.2f} GB")
    weights_fp4 = 2.74e12 * 0.5
    print(f"    weights @FP4 (all 2.74T) = {weights_fp4/1e12:.2f} TB  -> "
          f">= {weights_fp4/ (144*1e9):.0f} x 950DT just to hold weights")


if __name__ == "__main__":
    out = {}

    print("=" * 74)
    print("E1.1  single-layer crossover, DECODE (one token vs L cached)")
    print("=" * 74)
    print(f"  dense  : 4*Hq*d*L = {4*H_Q*D_HEAD:,.0f} * L  FLOPs   ({4*H_Q*D_HEAD/1024:.0f} KFLOP/token-of-context)")
    print(f"  sparse : 4*Hq*d*S = {4*H_Q*D_HEAD*S:,.0f}      FLOPs  (independent of L)")
    print(f"  indexer: 2*Hi*di*(L/4) = {2*IDX_H*IDX_D/COMPRESS:,.0f} * L  FLOPs"
          f"  = {2*IDX_H*IDX_D/COMPRESS/(4*H_Q*D_HEAD)*100:.2f}% of dense")
    Lc = crossover(axis="flops")
    Lb = crossover(axis="bytes")
    print(f"\n  -> compute crossover L* = {Lc:,.0f} tokens      prediction P1: [1950, 2150]")
    print(f"  -> bytes   crossover L* = {Lb:,.0f} tokens")
    out["decode_crossover_flops"] = Lc
    out["decode_crossover_bytes"] = Lb

    print("\n" + "=" * 74)
    print("E1.2  crossover, PREFILL (all L queries at once, causal)")
    print("=" * 74)
    Lp, idx_share = prefill_crossover(COMPRESS)
    Lp1, idx_share1 = prefill_crossover(1)      # no key compression
    print(f"  with 4x key compression : L* = {Lp:,.0f}   (indexer = {idx_share*100:.2f}% of dense FLOPs at L*)")
    print(f"  without compression     : L* = {Lp1:,.0f}")
    print(f"  delta from compression  : {(Lp1-Lp)/Lp1*100:+.1f}% of crossover   prediction P2: <15%")
    print(f"  pre-training uses 24K from scratch -> {24_000/Lp:.1f}x above crossover")
    out["prefill_crossover"] = Lp
    out["prefill_crossover_nocompress"] = Lp1

    print("\n" + "=" * 74)
    print("E1.3  KV capacity arithmetic  (prediction P7)")
    print("=" * 74)
    kv_capacity()

    print("\n" + "=" * 74)
    print("E1.4  is the crossover hardware-dependent?  (achieved % of FP4 peak)")
    print("=" * 74)
    print(f"  {'hardware':<14}{'L=8K':>10}{'L=32K':>10}{'L=256K':>10}{'L=1M':>10}   (sparse FLOPs / dense FLOPs)")
    for name, h in HW.items():
        row = []
        for L in (8_000, 32_000, 262_144, 1_000_000):
            d = dense(L)[0]; s = sparse_main()[0] + indexer(L)[0]
            row.append(s / d)
        print(f"  {name:<14}" + "".join(f"{v*100:9.1f}%" for v in row))
    print("  -> ratio is independent of hardware; only the achieved-% differs.")
    print("     (compute crossover is a property of the architecture, not the chip)")

    with open("results_e1.json", "w") as f:
        json.dump(out, f, indent=2)
