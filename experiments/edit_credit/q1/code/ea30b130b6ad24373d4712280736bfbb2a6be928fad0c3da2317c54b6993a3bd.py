import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maximum_kernel(X, Y, N, BLOCK: tl.constexpr):
    # y = max(x, 0): replace every negative value with 0.
    # A fixed grid of programs tiles over the flattened tensor with a plain
    # loop so the grid never wraps numel in min().
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask)
        y = tl.maximum(x, 0.0)
        tl.store(Y + offs, y, mask=mask)


@triton.jit
def _histc_kernel(Y, OUT, N, BINS: tl.constexpr, MIN_B, MAX_B, BLOCK: tl.constexpr):
    # Histogram of y over [MIN_B, MAX_B] with BINS bins, matching
    # torch.histc: idx = floor((y - MIN_B) / (MAX_B - MIN_B) * BINS),
    # clamped to [0, BINS - 1] so out-of-range values fall into the edge bins.
    # Each program tallies a tile of elements into a local bin counter and
    # atomically adds it into the shared integer histogram.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    bin_offs = tl.arange(0, BINS)
    scale = BINS / (MAX_B - MIN_B)

    for start in range(pid * BLOCK, N, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        y = tl.load(Y + offs, mask=mask)
        idx = tl.floor((y - MIN_B) * scale).to(tl.int32)
        idx = tl.where(mask, idx, 0)
        idx = tl.maximum(idx, 0)
        idx = tl.minimum(idx, BINS - 1)
        local = tl.sum(tl.where(idx[None, :] == bin_offs[:, None], 1, 0), axis=1)
        tl.atomic_add(OUT + bin_offs, local)


class ModelNew(nn.Module):
    def __init__(self, input_shape, bins, min_bin, max_bin):
        super().__init__()
        self.input_shape = input_shape
        self.bins = bins
        self.min_bin = min_bin
        self.max_bin = max_bin

    def forward(self, x):
        dev = x.device
        y = torch.empty_like(x)
        z = torch.zeros(self.bins, device=dev, dtype=torch.int64)
        n = x.numel()

        # Fixed 256-program grid tiling the flattened tensor with a loop.
        grid = (256,)
        _maximum_kernel[grid](x, y, n, BLOCK=1024)
        _histc_kernel[grid](y, z, n, self.bins, self.min_bin, self.max_bin,
                            BLOCK=1024)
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
