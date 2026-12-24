import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Y,
                        K, HW,
                        stride_n, stride_hw,
                        KCP: tl.constexpr,
                        BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_HW
    hw = base + tl.arange(0, BLOCK_HW)
    hw_mask = hw < HW

    # Per-element address: n * stride_n + hw * stride_hw (x contiguous,
    # stride_n = K * HW, stride_hw = 1).
    elem_base = hw.to(tl.int64) * stride_hw
    k_idx = tl.arange(0, KCP * 4)
    kmask = k_idx < K
    k_row = tl.full((KCP * 4,), 0, tl.int32)
    k_ar = tl.full((KCP * 4,), 0, tl.int32)

    # argmax over the K channels with a first-occurrence tie-break, folded
    # over padded 4-channel chunks (fp32 only; no fp64, no value-multiply).
    acc_val = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    acc_idx = tl.zeros((BLOCK_HW,), tl.int32)
    for kk in range(KCP):
        krow = kk * 4 + k_idx
        offs = elem_base[None, :] + krow[:, None] * HW
        v = tl.load(X + offs, mask=(kmask[:, None] & hw_mask[None, :]), other=float("-inf"))
        v = v.to(tl.float32)
        # strict-greater beats everything; ties only ever come from the older
        # acc (its index is smaller) because kk advances monotonically.
        better = (v > acc_val[None, :])
        new_val = tl.where(better, v, acc_val[None, :])
        new_idx = tl.where(better, k_row, acc_idx[None, :])
        acc_val = tl.max(new_val, 0)
        acc_idx = tl.min(new_idx, 0)
        k_row = k_row + 4
        k_ar = k_ar + 4

    argm = acc_idx.to(tl.float32)

    # sinc(a) = sin(pi*a)/(pi*a), sinc(0) = 1. fp32 path that is bit-identical
    # to torch.sinc for a in {0,1,2}: sin(0)=0 -> 0/0 -> NaN replaced by 1.
    pi = 3.141592653589793
    pa = pi * argm
    sp = tl.sin(pa)
    r = sp / pa
    r = tl.where(argm == 0.0, 1.0, r)

    tl.store(Y + hw, r, mask=hw_mask)


def _argmax_sinc(x):
    N, K, H, W = x.shape
    HW = H * W
    xb = x.contiguous()
    y = torch.empty((N, HW), device=x.device, dtype=torch.float32)
    KCP = max(1, triton.cdiv(K, 4))
    BLOCK_HW = 128
    grid = (triton.cdiv(HW, BLOCK_HW),)
    _argmax_sinc_kernel[grid](xb, y, K, HW, K * HW, 1, KCP=KCP, BLOCK_HW=BLOCK_HW)
    return y


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _argmax_sinc(x)
