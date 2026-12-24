import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out,
                           stride_r, stride_c,
                           clamp_val,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * stride_r + offs_n[None, :] * stride_c,
                mask=mask, other=-float("inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=1)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, axis=1)
    out = e / s[:, None]
    tl.store(Out + offs_m[:, None] * stride_r + offs_n[None, :] * stride_c,
             out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        dim = self.softmax_dim
        if dim == 0:
            N, M = x.shape
            out = torch.empty(N, M, dtype=x.dtype, device=x.device)
            BLOCK_M = triton.next_power_of_2(M)
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
            _clamp_softmax_kernel[grid](
                x, out, x.stride(0), x.stride(1),
                self.clamp_val, M, N,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        else:
            M, N = x.shape
            out = torch.empty(M, N, dtype=x.dtype, device=x.device)
            BLOCK_M = triton.next_power_of_2(M)
            BLOCK_N = triton.next_power_of_2(N)
            grid = (triton.cdiv(M, BLOCK_M),)
            _clamp_softmax_kernel[grid](
                x, out, x.stride(0), x.stride(1),
                self.clamp_val, M, N,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
        return out
