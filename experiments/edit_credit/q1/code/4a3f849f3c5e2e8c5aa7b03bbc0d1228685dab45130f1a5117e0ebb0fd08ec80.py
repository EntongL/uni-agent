import torch
import triton
import triton.language as tl


@triton.jit
def _cudallm_max_log2_kernel(X, Out, BLOCK: tl.constexpr, JCHUNK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    elems_per_i = 524288
    num_blocks_per_i = elems_per_i // BLOCK
    total_blocks = 64 * num_blocks_per_i
    blocks_per_prog = total_blocks // num_progs
    start = pid * blocks_per_prog
    end = start + blocks_per_prog
    num_jchunks = 128 // JCHUNK

    for blk in range(start, end):
        i = blk // num_blocks_per_i
        ob = blk % num_blocks_per_i
        out_off = ob * BLOCK
        base = i * 128 * 524288 + out_off
        # load first jchunk
        vals = tl.load(X + base + tl.arange(0, JCHUNK)[:, None] * 524288 + tl.arange(0, BLOCK)[None, :])
        result = tl.max(vals, 0)
        for jc in range(1, num_jchunks):
            vals = tl.load(X + base + (jc * JCHUNK + tl.arange(0, JCHUNK))[:, None] * 524288 + tl.arange(0, BLOCK)[None, :])
            result = tl.maximum(result, tl.max(vals, 0))
        result = tl.log2(result)
        tl.store(Out + i * 524288 + out_off + tl.arange(0, BLOCK), result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        BLOCK = 256
        JCHUNK = 32
        grid = (256,)
        _cudallm_max_log2_kernel[grid](x, out, BLOCK=BLOCK, JCHUNK=JCHUNK)
        return out
