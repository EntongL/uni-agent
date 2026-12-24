import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    probs = exp / denom
    result = (probs > 0.5).to(tl.int8)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        N = x.shape[-1]
        BLOCK = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _softmax_gt_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out.to(torch.bool)
