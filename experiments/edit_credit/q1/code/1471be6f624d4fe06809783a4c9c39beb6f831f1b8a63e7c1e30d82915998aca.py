import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        N, H, W, K, Keff,
                        BLOCK_HW: tl.constexpr,
                        KCP: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    hw = base + tl.arange(0, BLOCK_HW)
    hw_mask = hw < (H * W)
    x = tl.reshape(X, (Keff * N, H * W))
    n_idx = tl.arange(0, N)
    k_idx = tl.arange(0, KCP * 4)
    acc_val = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK_HW,), tl.int32)
    for kk in tl.static_range(KCP):
        krow = kk * 4 + k_idx
        kmask = krow < Keff
        row = krow[:, None] * N + n_idx[None, :]
        offs = row * (H * W) + hw[None, None, :]
        v = tl.load(x + offs, mask=(kmask[:, None, None]) & (hw[None, None, :] < (H * W)),
                    other=float("-inf"))
        v = v.to(tl.float32)
        better = (v > acc_val[None, None, :]) | (v == acc_val[None, None, :] & (kk < acc_idx[None, None, :]))
        new_val = tl.where(better, v, acc_val[None, None, :])
        new_idx = tl.where(better, tl.full((KCP * 4, N, BLOCK_HW), kk, tl.int32), acc_idx[None, None, :])
        acc_val = tl.max(new_val, (0, 1))
        acc_idx = tl.min(tl.where(better, new_idx, acc_idx[None, None, :]), (0, 1))
    a = acc_idx.to(tl.float32)
    pa = 3.141592653589793 * a
    sp = tl.sin(pa)
    num = tl.where(pa == 0.0, 0.0, sp)
    den = tl.where(pa == 0.0, 1.0, pa)
    r = num / den
    y = tl.reshape(Y, (N * Keff, H * W))
    tl.store(y + hw, r, mask=hw_mask)


def _argmax_sinc(x):
    N, K, H, W = x.shape
    HW = H * W
    Keff = max(1, triton.cdiv(K, 4)) * 4
    KCP = max(1, triton.cdiv(K, 4))
    xb = torch.full((Keff, N, HW), float("-inf"), device=x.device, dtype=torch.float32)
    xb[0:K] = x.permute(1, 0, 2, 3).view(K, N, HW)
    y = torch.empty((N, HW), device=x.device, dtype=torch.float32)
    BLOCK_HW = 128
    grid = (triton.cdiv(HW, BLOCK_HW),)
    _argmax_sinc_kernel[grid](xb, y, N, H, W, K, Keff, BLOCK_HW=BLOCK_HW, KCP=KCP)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argmax_sinc(x)
