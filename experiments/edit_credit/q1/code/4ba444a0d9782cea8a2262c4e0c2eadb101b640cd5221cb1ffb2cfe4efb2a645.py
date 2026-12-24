import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out,
                           stride_xr, stride_xc,
                           stride_om, stride_on,
                           clamp_val,
                           N,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    xptr = X + row * stride_xr + cols * stride_xc
    x = tl.load(xptr, mask=mask, other=-float("inf"))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    out = e / s
    optr = Out + row * stride_om + cols * stride_on
    tl.store(optr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        dim = self.softmax_dim
        if dim == 0:
            R, N = x.shape
            out = torch.empty(N, R, dtype=x.dtype, device=x.device)
            grid = (N,)
            _clamp_softmax_kernel[grid](
                x, out,
                x.stride(0), x.stride(1),
                out.stride(0), out.stride(1),
                self.clamp_val,
                R,
                BLOCK_SIZE=triton.next_power_of_2(R),
            )
        else:
            R, N = x.shape
            out = torch.empty(R, N, dtype=x.dtype, device=x.device)
            grid = (R,)
            _clamp_softmax_kernel[grid](
                x, out,
                x.stride(0), x.stride(1),
                out.stride(0), out.stride(1),
                self.clamp_val,
                N,
                BLOCK_SIZE=triton.next_power_of_2(N),
            )
        return out
