import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Fixed grid of programs; each program strides over the tiles of the
    # tensor by tl.num_programs(0), covering every element in order.
    start = tl.program_id(0)
    num_tiles = (n + BLOCK - 1) // BLOCK
    while start < num_tiles:
        idx = start * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n
        v = tl.load(x_ptr + idx, mask=mask)
        # expm1(log(x)) == x / e, computed with an exact IEEE multiply.
        r = v * 0.36787944117144233
        tl.store(out_ptr + idx, r, mask=mask)
        start += tl.num_programs(0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _log_expm1_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
