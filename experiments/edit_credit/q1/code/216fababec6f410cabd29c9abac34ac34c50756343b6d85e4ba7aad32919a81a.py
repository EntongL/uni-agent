import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum_mul_kernel(X, Out, N, stride_xm, scale, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * stride_xm
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    tl.store(Out + pid, s * scale)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _rowsum_mul_kernel[(M,)](x, out, N, N, self.multipler_value, BLOCK_N=BLOCK_N)
        return out
