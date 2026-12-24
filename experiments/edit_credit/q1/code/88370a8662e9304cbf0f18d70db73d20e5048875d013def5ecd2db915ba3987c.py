import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, C, BLOCK_N: tl.constexpr):
    # each program handles one (m, c) output element
    # x shape: (M, N, C) flattened; out shape: (M, C)
    idx = tl.program_id(0)
    c = idx % C
    m = idx // C
    n = tl.arange(0, BLOCK_N)
    mask = n < N
    ptr = x_ptr + (m * N + n) * C + c
    vals = tl.load(ptr, mask=mask, other=float('inf'))
    mval = tl.min(vals)
    tl.store(out_ptr + idx, mval * mval)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # input is (M, N, R, C); min over dim=1 -> result shape (M, R, C)
        M = shape[0]
        N = shape[1]
        R = shape[2]
        C = shape[3]
        out = torch.empty((M, R, C), device=x.device, dtype=x.dtype)
        # treat as (M, N, RC) for the reduction over N
        RC = R * C
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M * RC,)
        _min_mul_kernel[(grid,)](x, out, N, RC, BLOCK_N=BLOCK_N)
        return out
