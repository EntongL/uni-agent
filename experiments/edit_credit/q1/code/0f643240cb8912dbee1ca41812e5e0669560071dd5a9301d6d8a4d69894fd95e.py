import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(x_ptr, out_ptr, stride_m, stride_n,
                           clamp_val, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * stride_m + offs, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom
    tl.store(out_ptr + row * stride_n + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if x.dim() == 2:
            M, N = x.shape
            BLOCK_N = triton.next_power_of_2(N)
            _clamp_softmax_kernel[(M,)](
                x, out, x.stride(0), out.stride(0),
                self.clamp_val, N, BLOCK_N=BLOCK_N,
            )
            return out

        # General case: flatten everything except the softmax dim into rows.
        sd = self.softmax_dim
        if sd < 0:
            sd = x.dim() + sd
        N = x.shape[sd]
        R = 1
        for i in range(x.dim()):
            if i != sd:
                R *= x.shape[i]
        BLOCK_N = triton.next_power_of_2(N)
        _clamp_softmax_kernel[(R,)](
            x, out, x.stride(sd), out.stride(sd),
            self.clamp_val, N, BLOCK_N=BLOCK_N,
        )
        return out
