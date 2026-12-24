import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr,
                      batch_size, input_size,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // input_size
    i = pid % input_size

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < input_size
    ptr = x_ptr + (b * input_size + i) * input_size + offs
    x = tl.load(ptr, mask=mask)
    sign = tl.where(x > 0, 1.0, tl.where(x < 0, -1.0, 0.0))
    sign = tl.where(i >= offs, sign, 0.0)
    tl.store(out_ptr + (b * input_size + i) * input_size + offs, sign, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        batch_size, r, c = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(c)
        grid = (batch_size * r,)
        _tril_sign_kernel[grid](x, out, batch_size, c, BLOCK_SIZE=BLOCK_SIZE)
        return out
