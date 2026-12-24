import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, M, H, C, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    m_mask = offs_m < M
    h_mask = offs_h < H

    a_ptrs = x_ptr + offs_m[:, None] * (2 * C) + offs_h[None, :]
    b_ptrs = x_ptr + offs_m[:, None] * (2 * C) + C + offs_h[None, :]
    a = tl.load(a_ptrs, mask=m_mask[:, None] & h_mask[None, :], other=0.0)
    b = tl.load(b_ptrs, mask=m_mask[:, None] & h_mask[None, :], other=0.0)
    result = a * tl.sigmoid(b)
    out_ptrs = out_ptr + offs_m[:, None] * C + offs_h[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None] & h_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, W = x.shape
        C = W // 2
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)
        BLOCK_M = 32
        BLOCK_H = max(16, triton.next_power_of_2(C))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(C, BLOCK_H))
        _glu_kernel[grid](x, out, M, C, C, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
