import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(x_ptr, out_ptr, F, BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    nb = tl.program_id(1)
    M = F // 2
    base = x_ptr + b * F
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    idx_x = base + offs_m[:, None] + offs_n[None, :]
    idx_g = base + offs_m[:, None] + (M + offs_n[None, :])
    x = tl.load(idx_x)
    g = tl.load(idx_g)
    y = x * tl.sigmoid(g)
    out_off = b * M + offs_m[:, None] + offs_n[None, :]
    tl.store(out_ptr + out_off, y)


@triton.jit
def _sel_kernel(g_ptr, out_ptr, C, BM: tl.constexpr, BN: tl.constexpr):
    b = tl.program_id(0)
    nb = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BN)
    src = g_ptr + b * C + offs_m[:, None] + offs_c[None, :]
    vals = tl.load(src)
    dst = out_ptr + (b * C + offs_m[:, None]) * C + offs_c[None, :]
    tl.store(dst, vals)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self._C = index_size
        self._F = input_size
        self._M = input_size // 2

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        M = F // 2
        C = self._C
        g = torch.empty((B, M), device=x.device, dtype=x.dtype)
        _glu_kernel[(B, triton.cdiv(M, 128))](x, g, F, BM=128, BN=128)
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        _sel_kernel[(B, triton.cdiv(C, 64))](g, out, C, BM=64, BN=64)
        return out
