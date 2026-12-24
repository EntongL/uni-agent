import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, w_ptr, out_ptr, N, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(x_ptr + idx, mask=mask)
    c = tl.where(mask, idx, 0) % C
    w = tl.load(w_ptr + c, mask=mask)
    y = tl.where(x > 0, x, w * x)
    tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)
        self._num_parameters = num_parameters

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        c = self._num_parameters
        block = 128
        grid = ((n + block - 1) // block,)
        _prelu_kernel[grid](x, self.prelu1.weight, out, n, c, BLOCK=block)
        out2 = torch.empty_like(x)
        _prelu_kernel[grid](out, self.prelu2.weight, out2, n, c, BLOCK=block)
        return out2
