import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # Each program handles one (n, c, oh, ow) output element.
    pid = tl.program_id(0)
    # layout: ((n, c), oh, ow)
    ow = pid % OW
    oh = (pid // OW) % OH
    nc = pid // (OW * OH)
    c = nc % C
    n = nc // C

    # input spatial ranges for this output cell
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    base = (n * C + c) * H * W
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for h in range(h_start, h_end):
        for w in range(w_start, w_end):
            acc += tl.load(x_ptr + base + h * W + w)
            count += 1
    result = acc / count
    tl.store(out_ptr + pid, result)


@triton.jit
def _sort_kernel(
    x_ptr, sorted_ptr, indices_ptr,
    N, C, OH, OW,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program sorts one (n, c) plane of size M = OH*OW.
    pid = tl.program_id(0)
    base = pid * M
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float('inf'))
    # argsort via repeated comparison: produce sorted values and indices.
    # Use a simple selection-based sort using tl ops.
    # We'll do an insertion-style sort using a loop over positions.
    # For small M (49) this is fine.
    idx = tl.arange(0, BLOCK).to(tl.int32)
    # Build sorted result by repeatedly finding min.
    # Represent current unsorted set with a "used" mask.
    used = tl.zeros((BLOCK,), dtype=tl.int32)
    for pos in range(0, M):
        # candidate values: used ones set to +inf
        cand = tl.where(used == 1, float('inf'), vals)
        # find min value and its index
        min_val = tl.min(cand)
        # index of first occurrence of min_val
        is_min = (cand == min_val) & (used == 0)
        # pick smallest index among is_min
        min_idx = tl.min(tl.where(is_min, idx, BLOCK))
        tl.store(sorted_ptr + base + pos, min_val)
        tl.store(indices_ptr + base + pos, min_idx)
        used = tl.where(idx == min_idx, 1, used)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh, self.ow = int(output_size[0]), int(output_size[1])
        else:
            self.oh = self.ow = int(output_size)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.oh, self.ow
        M = OH * OW
        pooled = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid_pool = (N * C * OH * OW,)
        _adaptive_avg_pool_kernel[grid_pool](
            x, pooled, N, C, H, W, OH, OW,
            BLOCK=1, num_warps=1,
        )

        sorted_out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        indices_out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.int64)

        BLOCK = 64
        while BLOCK < M:
            BLOCK *= 2
        grid_sort = (N * C,)
        _sort_kernel[grid_sort](
            pooled, sorted_out, indices_out, N, C, OH, OW,
            M=M, BLOCK=BLOCK, num_warps=1,
        )
        return sorted_out, indices_out
