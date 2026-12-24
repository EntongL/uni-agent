import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out, M, HALF, sx_m, sx_k,
                BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = tl.arange(0, BLOCK_H)
    m_mask = offs_m < M
    h_mask = offs_h < HALF

    base = X + offs_m[:, None] * sx_m + offs_h[None, :] * sx_k
    a = tl.load(base, mask=m_mask[:, None] & h_mask[None, :], other=0.0)
    b = tl.load(base + HALF * sx_k, mask=m_mask[:, None] & h_mask[None, :], other=0.0)

    # GLU(a, b) = a * sigmoid(b): a = first half, b = second half
    res = a * tl.sigmoid(b)

    o_ptrs = Out + offs_m[:, None] * HALF + offs_h[None, :]
    tl.store(o_ptrs, res, mask=m_mask[:, None] & h_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.half = in_features // 2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        HALF = self.half
        out = torch.empty((M, HALF), device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_H = triton.next_power_of_2(HALF)
        grid = (triton.cdiv(M, BLOCK_M),)
        _glu_kernel[grid](x, out, M, HALF, x.stride(0), x.stride(1),
                          BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
