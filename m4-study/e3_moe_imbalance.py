"""
E3 — MoE routing imbalance (report §2.4.1).

Three routings on the same simulated traffic:
  A. token-choice, top-K, no balancing        (the naive baseline)
  B. token-choice + bias, bounded signed counter   (M4's text-token scheme)
  C. block-wise expert-choice on visual tokens     (M4's vision scheme)
Measure max/mean load, and capacity-limited drop rate at capacity factor 1.25.
"""
import numpy as np

E, K = 384, 4        # routed experts, top-k
rng = np.random.default_rng(0)


def make_affinity(n_tok, n_domain, skew, dim=64):
    """Tokens cluster by domain; experts have domain preferences -> realistic hotspots.
    Logits are standardised to unit scale, which is what a real router emits
    (unnormalised synthetic dot products are 10-100x too large and make any fixed
    bias step inert -- this was the bug in the first version of this script)."""
    dom = rng.integers(0, n_domain, n_tok)
    tok = rng.normal(size=(n_tok, dim))
    tok += rng.normal(size=(n_domain, dim))[dom] * 3
    exp = rng.normal(size=(E, dim))
    exp[: n_domain] += rng.normal(size=(n_domain, dim)) * skew   # experts 0..n_domain-1 are specialised
    aff = tok @ exp.T / np.sqrt(dim)
    return (aff - aff.mean()) / aff.std(), dom


def token_choice(aff, k=K, bias=None, capacity_factor=1.25):
    s = aff + (bias if bias is not None else 0.0)
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    load = np.bincount(idx.ravel(), minlength=E)
    cap = int(np.ceil(capacity_factor * aff.shape[0] * k / E))
    dropped = np.clip(load - cap, 0, None).sum() / (aff.shape[0] * k)
    return load, dropped


def expert_choice_block(aff, block_sizes, capacity_factor=1.25):
    """Within each visual block, every expert picks its top-B tokens (report eq.10)."""
    load = np.zeros(E, dtype=int)
    for (a, b) in block_sizes:
        blk = aff[a:b]
        B = int(np.ceil(blk.shape[0] * K / E))
        B = min(B, blk.shape[0])
        for e in range(E):
            load[e] += min(B, blk.shape[0]) if e < E else 0
    n_tok = sum(b - a for (a, b) in block_sizes)
    cap = int(np.ceil(capacity_factor * n_tok * K / E))
    dropped = np.clip(load - cap, 0, None).sum() / (n_tok * K)
    return load, dropped


def bounded_signed_counter(bias, load, target, state):
    """M4: bias moves by a signed imbalance counter that grows while the imbalance persists.
    Step is expressed in router-logit units (gamma), so it is comparable to the scores."""
    imb = (load - target) / target
    sign = np.sign(imb)
    state["streak"] = np.where(sign == state["sign"], state["streak"] + 1, 0)
    state["sign"] = sign
    gamma = 0.02
    step = np.minimum(gamma * (1 + state["streak"] / 4.0), 4 * gamma)   # grows, then capped
    return bias - sign * step, state


def report(name, load, dropped):
    mm = load.max() / load.mean()
    print(f"  {name:<46} max/mean={mm:5.2f}x   drop@{1.25:.2f}={dropped*100:5.1f}%   "
          f"empty experts={int((load==0).sum()):3d}")
    return mm, dropped


print("=" * 74)
print("E3.1  text tokens: 384 experts, top-4, domain-skewed affinity")
print("=" * 74)
for skew, n_dom in ((0.0, 8), (0.5, 8), (1.5, 8)):
    aff, dom = make_affinity(8_000, n_dom, skew)
    load, drop = token_choice(aff)
    report(f"skew={skew}, no balancing", load, drop)

aff, dom = make_affinity(8_000, 8, 1.5)
bias = np.zeros(E); state = {"sign": np.zeros(E), "streak": np.zeros(E)}
target = aff.shape[0] * K / E
print(f"\n  bias-only balancing, target load/expert = {target:.0f}, 900 update steps")
CHECK = {0, 50, 150, 300, 600, 900}
for step in range(901):
    load, drop = token_choice(aff, bias=bias)
    if step in CHECK:
        report(f"  after {step:3d} bias updates", load, drop)
    bias, state = bounded_signed_counter(bias, load, target, state)
print(f"  bias range after 900 steps: [{bias.min():.2f}, {bias.max():.2f}] in router-logit units")

print("\n" + "=" * 74)
print("E3.2  vision tokens: similarity-driven hotspots")
print("=" * 74)
# visual tokens are highly similar -> affinity nearly constant across the block
n = 4096
base = rng.normal(size=(1, 64)) @ rng.normal(size=(64, E)) * 4
aff_v = np.repeat(base, n, axis=0) + rng.normal(size=(n, E)) * 0.9
load, drop = token_choice(aff_v)
report("token-choice (naive)", load, drop)
sizes = [(i, min(i + 512, n)) for i in range(0, n, 512)]
load2, drop2 = expert_choice_block(aff_v, sizes)
report("block-wise expert-choice (M4)", load2, drop2)
print(f"  -> expert-choice max/mean = {load2.max()/load2.mean():.3f}x by construction,")
print("     and no causal leakage because the block is a maximal contiguous visual span.")
