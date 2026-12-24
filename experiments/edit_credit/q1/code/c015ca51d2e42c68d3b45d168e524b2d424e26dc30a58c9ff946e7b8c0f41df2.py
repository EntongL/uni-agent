import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, alpha_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x >= 0, x, a * x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _cosine_col_kernel(y_ptr, out_ptr, C, D, BLOCK_SIZE: tl.constexpr):
    # y: [B, C, D] contiguous; reduce over C (dim 1). out[b, d] = 1 / sqrt(sum_c y[b,c,d]^2)
    pid = tl.program_id(0)
    b = pid // D
    d = pid % D
    base = b * C * D + d
    dot = tl.zeros((), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_SIZE):
        offs = c0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        y = tl.load(y_ptr + base + offs * D, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(y * y)
    res = 1.0 / tl.sqrt(dot)
    tl.store(out_ptr + b * D + d, res)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        alpha = self.prelu.weight
        total = x.numel()
        y = torch.empty_like(x)
        _prelu_kernel[(triton.cdiv(total, 1024),)](x, alpha, y, total, BLOCK_SIZE=1024)

        shape = x.shape
        C = shape[1]
        D = 1
        for s in shape[2:]:
            D *= s
        B = shape[0]
        out = torch.empty(B, D, device=x.device, dtype=x.dtype)
        _cosine_col_kernel[(B * D,)](y, out, C, D, BLOCK_SIZE=triton.next_power_of_2(max(C, 1)))
        return out
