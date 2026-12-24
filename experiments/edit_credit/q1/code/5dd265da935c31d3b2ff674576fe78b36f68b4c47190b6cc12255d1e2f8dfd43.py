import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        N, K, HW, Keff,
                        BLOCK_HW: tl.constexpr,
                        KCP: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    hw = base + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW
    hw2 = tl.where(hw < HW, hw, HW - 1)
    k_idx = tl.arange(0, KCP * 4)
    elem_base = (hw2[None, :] * K + k_idx[:, None]) * HW
    acc_val = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK_HW,), tl.int32)
    for kk in tl.static_range(KCP):
        krow = kk * 4 + k_idx
        kmask = krow < K
        offs = elem_base + krow[:, None] * HW
        v = tl.load(X + offs, mask=(kmask[:, None] & hw_mask[None, :]), other=float("-inf"))
        v = v.to(tl.float32)
        better = (v > acc_val[None, :]) | (v == acc_val[None, :] & (kk < acc_idx[None, :]))
        new_val = tl.where(better, v, acc_val[None, :])
        new_idx = tl.where(better, tl.full((KCP * 4, BLOCK_HW), kk, tl.int32), acc_idx[None, :])
        acc_val = tl.max(new_val, 0)
        acc_idx = tl.min(tl.where(better, new_idx, acc_idx[None, :]), 0)
    a = acc_idx.to(tl.float32)
    pa = 3.141592653589793 * a
    sp = tl.sin(pa)
    num = tl.where(pa == 0.0, 0.0, sp)
    den = tl.where(pa == 0.0, 1.0, pa)
    r = num / den
    tl.store(Y + hw, r, mask=hw_mask)


def _argmax_sinc(x):
    N, K, H, W = x.shape
    HW = H * W
    xb = x.contiguous()
    y = torch.empty((N, HW), device=x.device, dtype=torch.float32)
    Keff = max(1, triton.cdiv(K, 4)) * 4
    KCP = max(1, triton.cdiv(K, 4))
    BLOCK_HW = 128
    grid = (triton.cdiv(HW, BLOCK_HW),)
    _argmax_sinc_kernel[grid](xb, y, N, K, HW, Keff, BLOCK_HW=BLOCK_HW, KCP=KCP)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argmax_sinc(x)
