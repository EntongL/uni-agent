import torch
import torch.nn as nn
import triton
import triton.language as tl
__all__ = ["ModelNew"]
def _fmax(a, b):
    return (a + b + tl.math.fabs(a - b)) * 0.5
def _fmin(a, b):
    return (a + b - tl.math.fabs(a - b)) * 0.5
def _rsqrt_f32(z):
    return tl.math.rsqrt(z.to(tl.float32)).to(z.dtype)
@triton.jit
def _rsqrt_kernel(X, Y, n_elem, BLOCK_SIZE):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elem
    x = tl.load(X + offs, mask=msk)
    tl.store(Y + offs, _rsqrt_f32(tl.abs(x).to(tl.float32) + 1e-5), mask=msk)
@triton.jit
def _avgpool1d_k3s2p1_kernel(P, O, M, C, L, OUT_L, BLK_C, BLK_L):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)
    c = pid_c * BLK_C + tl.arange(0, BLK_C)
    o = pid_o * BLK_L + tl.arange(0, BLK_L)
    mrow = pid_m * C + c
    col = 2 * o
    Pm = (P + (mrow * L))[:, None, :]
    a = tl.load(Pm + (col - 1)[None, :], mask=((col - 1)[None, :] >= 0) & ((col - 1)[None, :] < L), other=0.0)
    b = tl.load(Pm + col[None, :], mask=((col[None, :] >= 0) & (col[None, :] < L)), other=0.0)
    cc = tl.load(Pm + (col + 1)[None, :], mask=((col + 1)[None, :] >= 0) & ((col + 1)[None, :] < L), other=0.0)
    num = a + b + cc
    den = _fmax(1.0, _fmax((col - 1)[None, :] >= 0, (col + 1)[None, :] < L) * 2.0)
    tl.store(O + (mrow[:, None] * OUT_L + o[None, :]), (num / den).to(P.dtype.element_ty))
@triton.jit
def _rsqrt_pool1d_k3s2p1_fused(X, Y, M, C, L, OUT_L, BLK_C, BLK_L):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)
    c = pid_c * BLK_C + tl.arange(0, BLK_C)
    o = pid_o * BLK_L + tl.arange(0, BLK_L)
    mrow = pid_m * C + c
    col = 2 * o
    Xm = (X + (mrow * L))[:, None, :]
    a = tl.load(Xm + (col - 1)[None, :], mask=((col - 1)[None, :] >= 0) & ((col - 1)[None, :] < L), other=0.0)
    b = tl.load(Xm + col[None, :], mask=((col[None, :] >= 0) & (col[None, :] < L)), other=0.0)
    cc = tl.load(Xm + (col + 1)[None, :], mask=((col + 1)[None, :] >= 0) & ((col + 1)[None, :] < L), other=0.0)
    num = _rsqrt_f32(tl.abs(a).to(tl.float32) + 1e-5) + _rsqrt_f32(tl.abs(b).to(tl.float32) + 1e-5) + _rsqrt_f32(tl.abs(cc).to(tl.float32) + 1e-5)
    den = _fmax(1.0, _fmax((col - 1)[None, :] >= 0, (col + 1)[None, :] < L) * 2.0)
    tl.store(Y + (mrow[:, None] * OUT_L + o[None, :]), (num / den).to(X.dtype.element_ty))
class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.avg_pool1d = nn.AvgPool1d(kernel_size, stride=stride, padding=padding)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        BLK_C = max(1, min(triton.next_power_of_2(C), 64))
        BLK_L = max(1, min(triton.next_power_of_2(L), 64))
        OUT_L = (L + 2 * 1 - 3) // 2 + 1
        y = torch.empty((B, C, OUT_L), device=x.device, dtype=x.dtype)
        _rsqrt_pool1d_k3s2p1_fused[(B, triton.cdiv(C, BLK_C), triton.cdiv(OUT_L, BLK_L))](x, y, B, C, L, OUT_L, BLK_C, BLK_L)
        return y
