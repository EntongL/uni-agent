import torch
import torch.nn as nn
import triton
import triton.language as tl

__all__ = ["ModelNew"]


@triton.jit
def _rsqrt_kernel(X, Y, n_elem, BLOCK_SIZE):
    pid = tl.program_id(0)
    blk = pid * BLOCK_SIZE
    offs = blk + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elem
    x = tl.load(X + offs, mask=msk)
    y = tl.math.rsqrt(tl.abs(x).to(tl.float32) + 1e-5)
    tl.store(Y + offs, y.to(x.dtype), mask=msk)


@triton.jit
def _avgpool1d_k3s2p1_kernel(P, O, M, C, L, OUT_L, BLK_C, BLK_L):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)
    c = pid_c * BLK_C + tl.arange(0, BLK_C)
    o = pid_o * BLK_L + tl.arange(0, BLK_L)
    cmask = c < C
    omask = o < OUT_L
    mrow = pid_m * C + c
    col = 2 * o
    Pm = (P + (mrow[:, None] * L))[:, None, :]
    a = tl.load(Pm + (col - 1)[None, :], mask=cmask[:, None, None] & omask[None, :, None] & ((col - 1)[None, :] >= 0)[None, :, None], other=0.0)
    b = tl.load(Pm + col[None, :], mask=cmask[:, None, None] & omask[None, :, None], other=0.0)
    cc = tl.load(Pm + (col + 1)[None, :], mask=cmask[:, None, None] & omask[None, :, None] & ((col + 1)[None, :] < L)[None, :, None], other=0.0)
    ca = tl.where((col - 1)[None, :] >= 0, a, 0.0)
    cb = tl.where(omask[None, :], b, 0.0)
    ccc = tl.where((col + 1)[None, :] < L, cc, 0.0)
    num = ca + cb + ccc
    den = tl.where((col - 1)[None, :] >= 0, 1.0, 0.0) + 1.0 + tl.where((col + 1)[None, :] < L, 1.0, 0.0)
    avg = num / den
    omask2 = omask
    orow = pid_m * C + c
    tl.store(O + (orow[:, None] * OUT_L + o[None, :]), avg.to(P.dtype.element_ty), mask=cmask[:, None] & omask2[None, :])


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.avg_pool1d = nn.AvgPool1d(kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        BLK_C = max(1, min(triton.next_power_of_2(C), 64))
        BLK_L = max(1, min(triton.next_power_of_2(L), 64))
        BLK_E = 256
        P = torch.empty_like(x)
        n_elem = B * C * L
        grid_r = (triton.cdiv(n_elem, BLK_E),)
        _rsqrt_kernel[grid_r](x, P, n_elem, BLK_E)
        OUT_L = (L + 2 * 1 - 3) // 2 + 1
        out = torch.empty((B, C, OUT_L), device=x.device, dtype=x.dtype)
        grid_p = (B, triton.cdiv(C, BLK_C), triton.cdiv(OUT_L, BLK_L))
        _avgpool1d_k3s2p1_kernel[grid_p](P, out, B, C, L, OUT_L, BLK_C, BLK_L)
        return out
