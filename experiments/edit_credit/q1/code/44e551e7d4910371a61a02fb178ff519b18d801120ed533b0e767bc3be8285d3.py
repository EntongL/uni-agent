import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT, N, BINS: tl.constexpr, MIN_B, MAX_B,
                  BLOCK: tl.constexpr):
    # Single-launch, single-CTA histogram matching torch.histc exactly.
    #
    #   y   = max(x, 0)                       (the reference's torch.maximum step)
    #   idx = floor((y - MIN_B) / (MAX_B - MIN_B) * BINS), clamped to [0, BINS-1]
    # so out-of-range values fall into the edge bins, as torch.histc does.
    #
    # Design notes (chosen to avoid primitives that misbehave on the
    # BiSheng/Ascend backend for this problem):
    #   * One CTA only -> no cross-CTA atomics, no global-memory round-trip.
    #   * No bit-pack / shift-select and no scalar tensor indexing.
    #   * The only wide tensor is a per-element one-hot [BLOCK, BINS]
    #     (<= 20480 elements), summed over the block axis into acc [BINS].
    # The whole input is reduced in-register and stored directly to OUT.
    scale = BINS / (MAX_B - MIN_B)
    j = tl.arange(0, BINS)
    acc = tl.zeros((BINS,), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.maximum(x, 0.0)
        idx = tl.floor((y - MIN_B) * scale).to(tl.int32)
        idx = tl.maximum(idx, 0)
        idx = tl.minimum(idx, BINS - 1)
        onehot = (idx[:, None] == j[None, :]) & mask[:, None]   # [BLOCK, BINS]
        acc += tl.sum(onehot.to(tl.int32), axis=0)              # [BINS]
    tl.store(OUT + j, acc.to(tl.int64))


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
        # Single CTA reduces the whole input to a [BINS] histogram and stores it.
        _histc_kernel[(1,)](x, z, n, self.bins, self.min_bin, self.max_bin,
                            BLOCK=2048)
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
