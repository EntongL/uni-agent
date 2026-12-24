import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _histc_kernel(X, OUT, N, BINS: tl.constexpr, MIN_B, MAX_B,
                  BLOCK: tl.constexpr):
    # Single-launch histogram matching torch.histc exactly.
    #
    #   y   = max(x, 0)                       (the reference's torch.maximum step)
    #   idx = floor((y - MIN_B) / (MAX_B - MIN_B) * BINS), clamped to [0, BINS-1]
    # so out-of-range values fall into the edge bins, as torch.histc does.
    #
    # Parallel structure (no cross-program reduction, no 3-D tile, no scalar
    # tensor indexing):
    #   * Every one of the 256 programs walks the whole input in tiles of BLOCK.
    #   * For each tile it builds a per-row one-hot over the 100 bins
    #     (row == bin, a [BLOCK, BINS] tile) and sums it to a [BINS] partial.
    #   * That partial is accumulated into acc [BINS] across all tiles.
    #   * The BINS programs whose program_id is a bin id select their one-bin
    #     count and atomically add it to OUT.
    #
    # Each tile's one-hot uses only two broadcast vectors (idx [BLOCK] and
    # j [BINS]) -- no [1, BLOCK, BINS] expansion, which is what tripped the
    # previous attempt's "Cannot make_shape_compatible" at index 3 (1024 vs 100).
    pid = tl.program_id(0)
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
    if pid < BINS:
        # Select this program's single-bin count from the [BINS] vector.  Avoid
        # scalar tensor indexing (acc[pid]), which this Triton JIT rejects;
        # tl.sum(tl.where(...)) is fully supported.
        my_count = tl.sum(tl.where(j == pid, acc, 0))
        tl.atomic_add(OUT + pid, my_count)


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
        # Fixed grid of 256 programs; each walks the input in tiles and
        # atomically adds its per-bin partial. No min() on the grid, no atomics
        # on the tile.
        _histc_kernel[(256,)](x, z, n, self.bins, self.min_bin, self.max_bin,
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
