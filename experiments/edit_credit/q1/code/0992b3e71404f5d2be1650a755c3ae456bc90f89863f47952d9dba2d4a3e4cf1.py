import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out,
                           sxm, sxn, som, son,
                           clamp_val,
                           M, N,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # X and Out are 2-D tensors already oriented as (rows M, reduction cols N)
    # and allocated with row stride = N (contiguous in N).  The physical
    # element (m, n) lives at offset m * sxm + n * sxn.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(X + offs_m[:, None] * sxm + offs_n[None, :] * sxn,
                mask=mask, other=-float("inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=1)
    e = tl.exp(x - m[:, None])
    s = tl.sum(e, axis=1)
    out = e / s[:, None]
    tl.store(Out + offs_m[:, None] * som + offs_n[None, :] * son,
             out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        dim = self.softmax_dim
        if dim == 0:
            # softmax along axis 0 -> reduction over the first axis.
            M, N = x.shape
            xs = x.t()          # view: (N, M), row = original column, col = original row
            out = torch.empty(N, M, dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(M, 32),)
            _clamp_softmax_kernel[grid](
                xs, out, xs.stride(0), xs.stride(1),
                out.stride(0), out.stride(1),
                self.clamp_val, M, N,
                BLOCK_M=32, BLOCK_N=triton.next_power_of_2(N),
            )
        else:
            # softmax along axis 1 -> reduction over the second axis.
            M, N = x.shape
            xs = x
            out = torch.empty(M, N, dtype=x.dtype, device=x.device)
            grid = (triton.cdiv(M, 32),)
            _clamp_softmax_kernel[grid](
                xs, out, xs.stride(0), xs.stride(1),
                out.stride(0), out.stride(1),
                self.clamp_val, M, N,
                BLOCK_M=32, BLOCK_N=triton.next_power_of_2(N),
            )
        return out
