import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_apply(x_ptr, m_ptr, y_ptr, SCL, N,
                   BLOCK: tl.constexpr):
    # out = x * SCL * m  (faithful reference: m = max over channel dim 1,
    # keepdim, broadcast).  Elementwise fused apply in Triton.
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
        if self.dims == 1:
            m, _ = torch.max(x, dim=1, keepdim=True)
        else:
            m, _ = torch.max(x, dim=self.dims, keepdim=True)
        m = m.expand_as(x).contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _max_mul_apply[grid](x, m, y, float(self.scaling_factor), N,
                             BLOCK=BLOCK)
        return y
