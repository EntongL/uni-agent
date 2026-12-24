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
def _cosine_col_kernel(y_ptr, out_ptr, B, C, R, D, BLOCK_SIZE: tl.constexpr):
    # y: [B, C, R, D] contiguous. F.cosine_similarity(x, x) with dims=[1] reduces
    # over C (the PReLU param dim), yielding [B, R, D]; broadcast back to [B, C, R, D].
    # For each (b, r, d) column: val = 1 / sqrt(sum_c y[b, c, r, d]^2); store to all c.
    pid = tl.program_id(0)
    b = pid // (R * D)
    rem = pid % (R * D)
    r = rem // D
    d = rem % D
    row_stride = R * D
    base = b * C * row_stride + r * D + d
    dot = tl.zeros((), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_SIZE):
        offs = c0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        y = tl.load(y_ptr + base + offs * row_stride, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(y * y)
    val = 1.0 / tl.sqrt(dot)
    cidx = tl.arange(0, BLOCK_SIZE)
    cmask = cidx < C
    tl.store(out_ptr + base + cidx * row_stride, val, mask=cmask)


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
        B, C = shape[0], shape[1]
        R = 1
        for s in shape[2:]:
            R *= s
        out = torch.empty_like(x)
        _cosine_col_kernel[(B * R,)](y, out, B, C, R, 1, BLOCK_SIZE=triton.next_power_of_2(max(C, 1)))
        return out
