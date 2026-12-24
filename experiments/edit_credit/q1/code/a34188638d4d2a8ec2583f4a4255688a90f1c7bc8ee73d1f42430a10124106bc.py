import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_apply(x_ptr, m_ptr, y_ptr, SCL, N,
                   BLOCK: tl.constexpr):
    # Fused elementwise apply of the reference operator
    #   m = max over the channel dim (dims=1), keepdim=True, broadcast to all
    #   out = x * scaling_factor * m
    # on this Ascend backend: m is a faithful max over the channel axis (dims=1)
    # and the per-element multiply/broadcast is fused into this Triton kernel.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    mm = tl.load(m_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, x * SCL * mm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        # Reference reduces over dim=self.dims with keepdim=True, then
        # broadcasts (x * s * x_max).  Here dims=1 (channel axis), C=3.
        m, _ = torch.max(x, dim=self.dims, keepdim=True)
        m = m.expand_as(x).contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _max_mul_apply[grid](x, m, y, float(self.scaling_factor), N,
                             BLOCK=BLOCK)
        return y
