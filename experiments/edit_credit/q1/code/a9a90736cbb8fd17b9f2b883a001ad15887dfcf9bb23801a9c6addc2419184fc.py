import torch
import triton
import triton.language as tl


@triton.jit
def _cudallm_max_log2_kernel(X, Out, NUM_LBLOCKS: tl.constexpr, BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # total tiles = 64 * 512 * NUM_LBLOCKS
    total_tiles = 64 * 512 * NUM_LBLOCKS
    # each program handles a contiguous range of tiles
    start = pid * total_tiles // num_progs
    end = (pid + 1) * total_tiles // num_progs

    for tile in range(start, end):
        row = tile // NUM_LBLOCKS
        lb = tile % NUM_LBLOCKS
        i = row // 512
        k = row % 512
        l0 = lb * BLOCK_L

        # x[i, j, k, l] is at flat index: i * 128*524288 + j * 524288 + k * 1024 + l
        base = i * 128 * 524288 + k * 1024 + l0
        stride_j = 524288

        j_off = tl.arange(0, 128)
        l_off = tl.arange(0, BLOCK_L)
        vals = tl.load(X + base + j_off[:, None] * stride_j + l_off[None, :])
        result = tl.log2(tl.max(vals, 0))
        out_idx = i * 524288 + k * 1024 + l0
        tl.store(Out + out_idx + l_off, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        BLOCK_L = 256
        num_lblocks = x.shape[3] // BLOCK_L
        grid = (256,)
        _cudallm_max_log2_kernel[grid](x, out, NUM_LBLOCKS=num_lblocks, BLOCK_L=BLOCK_L)
        return out
