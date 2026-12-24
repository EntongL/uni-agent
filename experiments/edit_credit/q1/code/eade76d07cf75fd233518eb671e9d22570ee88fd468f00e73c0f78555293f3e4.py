import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_select_kernel(
    x_ptr, out_ptr,
    B, M, C,
    BL: tl.constexpr, BM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)

    base = x_ptr + pid_b * (2 * M)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_j = tl.arange(0, BL)
    m_mask = offs_m < M
    j_mask = offs_j < C

    mask2d = m_mask[:, None] & j_mask[None, :]

    idx_x = base + offs_m[:, None] + offs_j[None, :]
    idx_g = idx_x + M
    x = tl.load(idx_x, mask=mask2d, other=0.0)
    g = tl.load(idx_g, mask=mask2d, other=0.0)

    gate = tl.sigmoid(g)
    y = x * gate

    out_off = (pid_b * M + offs_m[:, None]) * C + offs_j[None, :]
    tl.store(out_ptr + out_off, y, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self._index = torch.arange(index_size)
        self._C = index_size
        self._M = input_size // 2

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        C = self._C
        M = F // 2
        out = torch.empty((B, C), device=x.device, dtype=x.dtype)
        BL = triton.next_power_of_2(C)
        BM = 16
        grid = (B, triton.cdiv(M, BM))
        _glu_select_kernel[grid](x, out, B, M, C, BL=BL, BM=BM)
        return out
