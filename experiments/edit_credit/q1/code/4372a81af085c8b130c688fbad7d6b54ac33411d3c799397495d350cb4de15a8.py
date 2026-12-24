import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isneginf_relu_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = N
    for i in range(pid * BLOCK, total, num_progs * BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        result = tl.where(x == float('-inf'), 1.0, 0.0)
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_size = 4096

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n = x.numel()
        grid = (256,)
        _isneginf_relu_kernel[grid](x, out, n, BLOCK=self.block_size)
        return out
