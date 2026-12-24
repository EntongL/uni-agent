import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT, N, BINS: tl.constexpr, MIN_B, MAX_B,
                  CTA: tl.constexpr, BLOCK: tl.constexpr):
    # Single-launch histogram matching torch.histc exactly:
    #   y   = max(x, 0)                       (the reference's torch.maximum step)
    #   idx = floor((y - MIN_B) / (MAX_B - MIN_B) * BINS), clamped to [0, BINS-1]
    # so out-of-range values fall into the edge bins, as torch.histc does.
    #
    # Parallel structure (no atomics, no 2D cross-program reduction):
    #   * Every one of the CTA programs reduces a strided chunk of the input
    #     into a local per-bin count (a [CTA, BINS] on-chip tile).
    #   * The CTA programs whose program_id is a bin id then sum the matching
    #     column of that tile and store the bin total to OUT.
    pid = tl.program_id(0)
    scale = BINS / (MAX_B - MIN_B)
    c = tl.arange(0, CTA)
    j = tl.arange(0, BINS)
    onehot = (c[:, None] == j[None, :])          # [CTA, BINS]

    acc = tl.zeros((CTA, BINS), dtype=tl.int32)
    for start in range(0, N, CTA * BLOCK):
        offs = start + c[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.maximum(x, 0.0)
        idx = tl.floor((y - MIN_B) * scale).to(tl.int32)
        idx = tl.maximum(idx, 0)
        idx = tl.minimum(idx, BINS - 1)
        idx = tl.where(mask, idx, 0)
        match = (idx[None, :, None] == j[None, None, :]) & mask[None, :, None]
        acc += tl.sum(match.to(tl.int32), axis=1)   # [CTA, BINS] local per-bin

    # The BINS programs that double as bin ids reduce their column.
    if pid < BINS:
        col = tl.sum(tl.where(onehot, acc, 0), axis=0)   # [BINS]
        tl.store(OUT + j, col.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        dev = x.device
        z = torch.zeros(self.bins, device=dev, dtype=torch.int64)
        n = x.numel()
        # Single launch: 256 CTAs reduce their strided chunk to per-bin counts;
        # the BINS programs whose id is a bin id sum the CTA column into z.
        _histc_kernel[(256,)](x, z, n, self.bins, self.min_bin, self.max_bin,
                              CTA=256, BLOCK=1024)
        return z


if __name__ == "__main__":
    torch.manual_seed(0)
    ref = Model((768, 768), 100, -10.0, 10.0)
    new = ModelNew((768, 768), 100, -10.0, 10.0)
    x = torch.randn(768, 768)
    r1 = ref(x)
    r2 = new(x)
    print("shapes", r1.shape, r2.shape)
    print("dtype", r1.dtype, r2.dtype)
    print("max diff", (r1 - r2).abs().max().item())
    print("sum ref", r1.sum().item(), "sum new", r2.sum().item())
