"""
E4 — does MSA2's block selection keep the attention mass? (report §2.1, P5/P6)

Model: the Main Branch wants the tokens with the highest logits. The Index Branch
sees a *pooled* key (4x compressed, one score per 16-token block) plus noise.
So index score(block) = mean(main logits in block) + noise.

Question 1 (P5): attention-mass coverage of the 128 selected blocks.
Question 2 (P6): does the *first* selected block (highest index score) contain the
                 global argmax?  This is the assumption behind the report's
                 "speculative online softmax" 10% kernel speedup.
"""
import numpy as np

L, BLOCK, NBLK_SEL = 16384, 16, 128
NQ = 256
rng = np.random.default_rng(1)
SEL = NBLK_SEL * BLOCK


def make_logits(M, scatter, base=8.0):
    """M 'relevant' tokens per query, either contiguous regions or scattered."""
    logits = rng.normal(0, 1, L)
    pos = []
    if scatter == "contig":
        R = max(1, M // 128)
        starts = rng.integers(0, L - 300, R)
        per = M // R
        for s in starts:
            pos.extend(range(s, s + per))
    else:
        pos = rng.choice(L - 300, M, replace=False)
    pos = np.array(pos[:M])
    logits[pos] += base
    logits[0] += base                   # sink
    logits[-64:] += base                # local window
    return logits


def run(M, scatter, noise):
    logits = make_logits(M, scatter)
    p = np.exp(logits - logits.max()); p /= p.sum()
    blocks = logits.reshape(-1, BLOCK).mean(axis=1)          # 4x-pooled index key
    idx = blocks + rng.normal(0, noise, blocks.shape[0])
    order = np.argsort(-idx)[:NBLK_SEL]
    mask = np.zeros(L, bool)
    for b in order:
        mask[b * BLOCK:(b + 1) * BLOCK] = True
    cov = p[mask].sum()
    # oracle block selector: no pooling error, same 2048-token budget
    orc = np.argsort(-blocks)[:NBLK_SEL]
    m2 = np.zeros(L, bool)
    for b in orc:
        m2[b * BLOCK:(b + 1) * BLOCK] = True
    # P6, correctly operationalised: the speculative-online-softmax reference m is
    # taken from the FIRST selected block. What matters is not whether that block
    # holds the argmax but whether (global max - first-block max) stays inside the
    # exponent's safe range. Online softmax is algebraically invariant to m; only
    # overflow matters.
    first_blk = order[0]
    m_first = logits[first_blk * BLOCK:(first_blk + 1) * BLOCK].max()
    gap = logits.max() - m_first
    return cov, p[m2].sum(), gap


print("=" * 78)
print("E4.1  attention-mass coverage vs number of relevant tokens  (noise=0)")
print("=" * 78)
print(f"  L={L}, block={BLOCK}, selected={SEL} tokens ({NBLK_SEL} blocks)")
print(f"  {'M_true':>8}{'contig cov':>12}{'public oracle':>15}{'scatter cov':>13}{'scatter oracle':>16}"
      f"{'min(1,2048/M)':>15}")
for M in (64, 256, 512, 1024, 2048, 4096, 8192):
    c1, o1, _ = run(M, "contig", 0.0)
    c2, o2, _ = run(M, "scatter", 0.0)
    print(f"  {M:>8}{c1:>12.3f}{o1:>15.3f}{c2:>13.3f}{o2:>16.3f}{min(1,SEL/M):>15.3f}")

print("\n" + "=" * 78)
print("E4.2  index-score noise sensitivity  (M=512 contig, M=4096 scatter)")
print("=" * 78)
print(f"  {'noise':>7}{'M=512 contig':>16}{'M=4096 scatter':>18}")
for noise in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
    a = run(512, "contig", noise)[0]
    b = run(4096, "scatter", noise)[0]
    print(f"  {noise:>7.1f}{a:>16.3f}{b:>18.3f}")

print("\n" + "=" * 78)
print("E4.3  P6 re-operationalised: exponent-range gap of the first selected block")
print("      gap = max(selected logits) - max(logits inside first selected block)")
print("      online softmax is algebraically invariant to the reference; only overflow matters")
print("=" * 78)
print(f"  {'regime':>22}{'mean gap':>10}{'P(gap=0)':>10}{'P(gap>4)':>10}{'P(gap>11)':>11}")
for M, sc, label, nz in ((128, "contig", "concentrated M=128", 0.0),
                         (512, "contig", "concentrated M=512", 0.0),
                         (1024, "contig", "concentrated M=1024", 0.0),
                         (4096, "scatter", "spread M=4096", 0.0),
                         (8192, "scatter", "spread M=8192", 0.0),
                         (512, "contig", "concentrated M=512", 1.0),
                         (512, "contig", "concentrated M=512", 2.0)):
    gaps = np.array([run(M, sc, nz)[2] for _ in range(40)])
    print(f"  {label + f'  n={nz}':>22}{gaps.mean():>10.2f}{(gaps < 1e-6).mean():>10.2f}"
          f"{(gaps > 4).mean():>10.2f}{(gaps > 11).mean():>11.2f}")
print("  fp16 exp safe range ~ 11 in units of natural log; fp32 ~ 80.")
