import torch
import triton
import triton.language as tl


@triton.jit
def _cudallm_max_log2_kernel(X, Out, BLOCK_L: tl.constexpr, BLOCK_J: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_lblocks = 1024 // BLOCK_L
    total_tiles = 64 * 512 * num_lblocks
    start = pid * total_tiles // num_progs
    end = (pid + 1) * total_tiles // num_progs

    for tile in range(start, end):
        row = tile // num_lblocks
        lb = tile % num_lblocks
        i = row // 512
        k = row % 512
        l0 = lb * BLOCK_L

        base = i * 128 * 524288 + k * 1024 + l0
        stride_j = 524288

        l_off = tl.arange(0, BLOCK_L)
        # load first chunk to initialize result
        vals = tl.load(X + base + tl.arange(0, BLOCK_J)[:, None] * stride_j + l_off[None, :])
        result = tl.max(vals, 0)
        for j0 in range(BLOCK_J, 128, BLOCK_J):
            vals = tl.load(X + base + (j0 + tl.arange(0, BLOCK_J))[:, None] * stride_j + l_off[None, :])
            result = tl.maximum(result, tl.max(vals, 0))

        result = tl.log2(result)
        out_idx = i * 524288 + k * 1024 + l0
        tl.store(Out + out_idx + l_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        BLOCK_L = 64
        BLOCK_J = 16
        grid = (256,)
        _cudallm_max_log2_kernel[grid](x, out, BLOCK_L=BLOCK_L, BLOCK_J=BLOCK_J)
        return out
