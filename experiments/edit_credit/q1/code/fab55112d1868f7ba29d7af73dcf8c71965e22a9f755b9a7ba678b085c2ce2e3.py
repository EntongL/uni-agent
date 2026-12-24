import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_stack_kernel(x1_ptr, x2_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    a = tl.load(x1_ptr + row * N + offs, mask=mask, other=0.0)
    b = tl.load(x2_ptr + row * N + offs, mask=mask, other=0.0)
    dot = tl.sum(a * b)
    norm_a = tl.sqrt(tl.sum(a * a))
    norm_b = tl.sqrt(tl.sum(b * b))
    denom = norm_a * norm_b
    sim = tl.where(denom == 0, 0.0, dot / denom)
    tl.store(out_ptr + row * 2 + 0, sim)
    tl.store(out_ptr + row * 2 + 1, 1.0 - sim)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows = x1.shape[0]
        N = x1.shape[1]
        out = torch.empty((rows, 2), dtype=x1.dtype, device=x1.device)
        BLOCK_N = triton.next_power_of_2(N)
        _cosine_stack_kernel[(rows,)](x1, x2, out, N, BLOCK_N=BLOCK_N)
        return out
