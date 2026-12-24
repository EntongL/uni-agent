import torch
import triton
import triton.language as tl


@triton.jit
def _abs_all_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    x = tl.abs(x)
    # all(x, dim=1): true if every element is nonzero
    result = tl.min(tl.where(x != 0, 1, 0))
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _abs_all_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
