import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sign_xor_kernel(x_ptr, xor_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.where(x > 0, 1, tl.where(x < 0, -1, 0)).to(tl.int64)
    xv = tl.load(xor_ptr + (offs % (N // 128)), mask=mask).to(tl.int64)
    result = s ^ xv
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, xor_value_shape):
        super().__init__()
        self.input_shape = input_shape
        self.xor_value = nn.Parameter(torch.randn(xor_value_shape))

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _sign_xor_kernel[grid](x, self.xor_value, out, N, BLOCK=BLOCK)
        return out
