import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        N, H, W, K,
                        BLOCK_HW: tl.constexpr,
                        KCP: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    hw = base + tl.arange(0, BLOCK_HW)
    hw_mask = hw < (H * W)
    x = tl.reshape(X, (N * K, H * W))
    acc_val = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK_HW,), tl.int32)
    for kk in tl.static_range(KCP):
        row = kk * N + N * tl.arange(0, N)
        offs = row[:, None] * (H * W) + hw[None, :]
        v = tl.load(x + offs, mask=(hw[None, :] < (H * W)), other=float("-inf"))
        v = v.to(tl.float32)
        better = (v > acc_val[None, :]) | (v == acc_val[None, :] & (kk < acc_idx[None, :]))
        new_val = tl.where(better, v, acc_val[None, :])
        new_idx = tl.where(better, tl.full((N, BLOCK_HW), kk, tl.int32), acc_idx[None, :])
        acc_val = tl.max(new_val, 0)
        acc_idx = tl.min(tl.where(better, new_idx, acc_idx[None, :]), 0)
    a = acc_idx.to(tl.float32)
    pa = 3.141592653589793 * a
    sp = tl.sin(pa)
    num = tl.where(pa == 0.0, 0.0, sp)
    den = tl.where(pa == 0.0, 1.0, pa)
    r = num / den
    y = tl.reshape(Y, (N * K, H * W))
    tl.store(y + hw, r, mask=hw_mask)


def _argmax_sinc(x):
    N, K, H, W = x.shape
    y = torch.empty((N, H, W), device=x.device, dtype=torch.float32)
    HW = H * W
    KCP = max(1, triton.cdiv(K, 4))
    Keff = KCP * 4
    xb = x.permute(0, 1, 2, 3).contiguous().view(N, K, HW)
    xb = xb.view(N * K, HW)
    if Keff > K:
        pad = torch.full((N, Keff - K, HW), float("-inf"), device=x.device, dtype=torch.float32)
        xb = torch.cat([xb, pad], dim=1).contiguous()
    xb = xb.view(-1)
    BLOCK_HW = 128
    grid = (triton.cdiv(HW, BLOCK_HW),)
    _argmax_sinc_kernel[grid](xb, y, N, H, W, K, BLOCK_HW=BLOCK_HW, KCP=KCP)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argmax_sinc(x)
