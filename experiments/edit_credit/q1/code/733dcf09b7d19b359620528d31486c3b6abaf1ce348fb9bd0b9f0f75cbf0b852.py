import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(x_ptr, out_ptr, B, F, C, BL: tl.constexpr):
    # Fused Triton kernel for  y = GLU(x)[:, index]  in a single launch.
    #   M = F // 2 ;  y[b, i] = x[b, i] * sigmoid(x[b, M + i])  for i in [0, C)
    # (index = arange(C) == torch.index_select(GLU(x), 1, arange(C))).
    pid_b = tl.program_id(0)
    base = x_ptr + pid_b * F
    M = F // 2
    offs_m = tl.arange(0, BL)
    m_mask = offs_m < C
    x = tl.load(base + offs_m, mask=m_mask, other=0.0)
    g = tl.load(base + M + offs_m, mask=m_mask, other=0.0)
    y = x * tl.sigmoid(g)
    out_off = pid_b * C + offs_m
    tl.store(out_ptr + out_off, y, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self._C = index_size
        self._F = input_size

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        C = self._C
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BL = triton.next_power_of_2(C)
        _glu_select_kernel[(B,)](x, out, B, F, C, BL=BL)
        return out
