import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_normalize_kernel(
    x_ptr,          # (B, S, D)
    y_ptr,          # (S, D, B)
    B, S, D,
    p,
    BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)          # index over (D * B) columns
    d = pid // B
    b = pid % B

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < S

    # x[b, s, d]  stride: b -> S*D, s -> D, d -> 1
    col = tl.load(x_ptr + b * (S * D) + offs_s * D + d, mask=mask_s, other=0.0)

    if p == 2:
        val = tl.sqrt(tl.sum(col * col))
    else:
        a = tl.abs(col)
        ap = tl.exp(tl.log(a + 1e-12) * p)
        val = tl.sum(ap)

    eps = 1e-12
    norm = tl.where(val < eps, 1.0, val)
    out = col / norm

    # y[s, d, b]  stride: s -> D*B, d -> B, b -> 1
    tl.store(y_ptr + offs_s * (D * B) + d * B + b, out, mask=mask_s)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        y = torch.empty((S, D, B), dtype=x.dtype, device=x.device)
        BLOCK_S = triton.next_power_of_2(S)
        grid = (D * B,)
        _transpose_normalize_kernel[grid](x, y, B, S, D, float(self.p), BLOCK_S=BLOCK_S)
        return y
