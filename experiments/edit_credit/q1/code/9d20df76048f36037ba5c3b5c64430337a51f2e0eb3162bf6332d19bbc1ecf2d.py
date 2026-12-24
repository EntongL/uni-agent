import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(X, Out, M, N, P, BLOCK_NP: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * M
    # flatten the last two dims (N, P) into a 2D block
    np = N * P
    m_row = base
    # load a block of size (BLOCK_M=1, BLOCK_NP) covering one output row
    col = tl.arange(0, BLOCK_NP)
    mask = col < np
    vals = tl.load(X + m_row * np + col, mask=mask, other=float('inf'))
    result = tl.min(vals)
    out_val = result * result
    tl.store(Out + pid, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (M, N, P); min over dim=1 means min over the (N*P) trailing dims
        M = shape[0]
        np = 1
        for s in shape[1:]:
            np *= s
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_NP = 128
        while BLOCK_NP < np:
            BLOCK_NP *= 2
        grid = (M,)
        _min_mul_kernel[grid](x, out, M, np, np, BLOCK_NP=BLOCK_NP)
        return out
