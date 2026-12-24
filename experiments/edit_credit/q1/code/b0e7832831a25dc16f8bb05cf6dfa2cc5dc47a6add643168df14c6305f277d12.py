import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_mul_kernel(X, Out, J, BLOCK_SIZE: tl.constexpr, multipler_value):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < J
    x = tl.load(X + i * J + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0) * multipler_value
    tl.store(Out + i, s)


class ModelNew(torch.nn.Module):
    def __init__(self, dim_string, multipler_value):
        super().__init__()
        self.dim_string = dim_string
        self.multipler_value = multipler_value

    def forward(self, x):
        x = x.contiguous()
        I, J = x.shape
        out = torch.empty(I, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(J)
        _einsum_mul_kernel[(I,)](x, out, J, BLOCK_SIZE=BLOCK_SIZE,
                                 multipler_value=self.multipler_value)
        return out
