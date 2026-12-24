import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, NP, BLOCK_NP: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK_NP)
    mask = col < NP
    vals = tl.load(X + pid * NP + col, mask=mask, other=3.4028234663852886e38)
    result = tl.min(vals)
    out_val = result * result
    tl.store(Out + pid, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M = shape[0]
        np = 1
        for s in shape[1:]:
            np *= s
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_NP = 32
        while BLOCK_NP < np:
            BLOCK_NP *= 2
        grid = (M,)
        _min_mul_kernel[grid](x, out, np, BLOCK_NP=BLOCK_NP)
        return out
