import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BH: tl.constexpr, BW: tl.constexpr,
):
    # Each program handles one (n, c, oh, ow) output element.
    pid = tl.program_id(0)
    ow = pid % OW
    oh = (pid // OW) % OH
    nc = pid // (OW * OH)
    c = nc % C
    n = nc // C

    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW

    base = (n * C + c) * H * W
    h_offs = tl.arange(0, BH)
    w_offs = tl.arange(0, BW)
    h_mask = h_offs < (h_end - h_start)
    w_mask = w_offs < (w_end - w_start)
    mask = h_mask[:, None] & w_mask[None, :]
    ptrs = x_ptr + base + (h_start + h_offs)[:, None] * W + (w_start + w_offs)[None, :]
    vals = tl.load(ptrs, mask=mask, other=0.0)
    count = tl.sum(h_mask.to(tl.float32)) * tl.sum(w_mask.to(tl.float32))
    result = tl.sum(vals) / count
    tl.store(out_ptr + pid, result)


@triton.jit
def _sort_kernel(
    x_ptr, sorted_ptr, indices_ptr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Each program sorts one (n, c) plane of size M = OH*OW.
    pid = tl.program_id(0)
    base = pid * M
    idx = tl.arange(0, BLOCK).to(tl.int32)
    mask = idx < M
    vals = tl.load(x_ptr + base + idx, mask=mask, other=float('inf'))
    used = tl.zeros((BLOCK,), dtype=tl.int32)
    for pos in range(0, M):
        cand = tl.where(used == 1, float('inf'), vals)
        min_val = tl.min(cand)
        is_min = (cand == min_val) & (used == 0)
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

        # max kernel size for a single output cell
        kh = (H + OH - 1) // OH
        kw = (W + OW - 1) // OW
        BH = 1
        while BH < kh:
            BH *= 2
        BW = 1
        while BW < kw:
            BW *= 2

        grid_pool = (N * C * OH * OW,)
        _adaptive_avg_pool_kernel[grid_pool](
            x, pooled, N, C, H, W, OH, OW,
            BH=BH, BW=BW, num_warps=1,
        )

        sorted_out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        indices_out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.int64)

        BLOCK = 64
        while BLOCK < M:
            BLOCK *= 2
        grid_sort = (N * C,)
        _sort_kernel[grid_sort](
            pooled, sorted_out, indices_out,
            M=M, BLOCK=BLOCK, num_warps=1,
        )
        return sorted_out, indices_out
