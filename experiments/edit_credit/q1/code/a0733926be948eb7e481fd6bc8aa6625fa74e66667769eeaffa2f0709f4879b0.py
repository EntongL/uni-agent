import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_ge_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x32 = x.to(tl.float32)
    # sigmoid(x) = 1 / (1 + exp(-x)); compute in fp32 then compare to 0.5.
    sig = 1.0 / (1.0 + tl.exp(-x32))
    res = sig >= 0.5
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _sigmoid_ge_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
