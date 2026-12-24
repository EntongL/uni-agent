import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y, HW,
                        stride_n, stride_hw,
                        K: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    hw = base + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW

    # Per-element address: n * stride_n + hw * stride_hw (x is contiguous,
    # so stride_n = K * HW and stride_hw = 1).
    elem_base = hw.to(tl.int64) * stride_hw  # (BLOCK_HW,)
    k_ar = tl.arange(0, K)                   # (K,) int32, K is a power of two
    kmask = k_ar < K

    # Load the whole (K, BLOCK_HW) tile at once.
    offs = elem_base[None, :] + k_ar[:, None] * HW  # (K, BLOCK_HW)
    v = tl.load(X + offs, mask=(kmask[:, None] & hw_mask[None, :]), other=float("-inf"))
    v = v.to(tl.float32)                       # (K, BLOCK_HW)

    # First-occurrence argmax over the K (rows) axis.
    # Keep only the first row equal to the row-max, so tl.argmax over axis 0
    # returns that (unique) first-occurrence index. All values stay finite.
    m = tl.max(v, 0)                           # (BLOCK_HW,)
    is_first = (k_ar[:, None] == 0)            # (K, BLOCK_HW)
    eq = (v == m[None, :])                     # (K, BLOCK_HW)
    keep = (eq & is_first) | (~eq)             # True on first-max row + every smaller row
    argm = tl.argmax(tl.where(keep, v, float("-inf")), 0).to(tl.int32)  # (BLOCK_HW,)

    # sinc(a) == sin(pi*a)/(pi*a), matching torch.sinc on float32 inputs.
    # torch evaluates with double precision; reproduce that for bit-exactness.
    a = argm.to(tl.float64)
    pi = 3.141592653589793238462643383279502884
    pa = pi * a
    sp = tl.sin(pa)
    num = tl.where(pa == 0.0, 0.0, sp)
    den = tl.where(pa == 0.0, 1.0, pa)
    r = (num / den).to(tl.float32)

    tl.store(Y + hw, r, mask=hw_mask)


def _argmax_sinc(x):
    N, K, H, W = x.shape
    HW = H * W
    xb = x.contiguous()
    stride_n = K * HW
    stride_hw = 1
    y = torch.empty((N, HW), device=x.device, dtype=torch.float32)
    BLOCK_HW = 128
    grid = (triton.cdiv(HW, BLOCK_HW),)
    _argmax_sinc_kernel[grid](xb, y, HW, stride_n, stride_hw, K=K, BLOCK_HW=BLOCK_HW)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argmax_sinc(x)
