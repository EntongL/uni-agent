import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT, N, BINS: tl.constexpr, MIN_B, MAX_B, BLOCK: tl.constexpr):
    # One program per bin, matching torch.histc exactly:
    #   y   = max(x, 0)                      (the reference's torch.maximum step)
    #   idx = floor((y - MIN_B) / (MAX_B - MIN_B) * BINS), clamped to [0, BINS-1]
    # so out-of-range values fall into the edge bins, as torch.histc does.
    # The maximum and the histogram are fused into this single kernel launch:
    # each program scans the whole (already max'd) input in BLOCK tiles and
    # counts the elements whose bin index equals its own bin.  No 2D tile and
    # no atomics, so the on-chip buffer stays small.
    b = tl.program_id(0)
    scale = BINS / (MAX_B - MIN_B)
    cnt = tl.zeros((), dtype=tl.int32)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.maximum(x, 0.0)
        idx = tl.floor((y - MIN_B) * scale).to(tl.int32)
        idx = tl.maximum(idx, 0)
        idx = tl.minimum(idx, BINS - 1)
        cnt += tl.sum(tl.where(idx == b, 1, 0))
    tl.store(OUT + b, cnt.to(tl.int64))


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
        # Single launch: one program per bin scans the input (applying max(x,0)
        # on the fly) and counts its bin.
        _histc_kernel[(self.bins,)](x, z, n, self.bins, self.min_bin,
                                    self.max_bin, BLOCK=1024)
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
