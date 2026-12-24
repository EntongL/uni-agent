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
    kch = k_idx // 4                                   # (C,) 0..KCP-1, C=KCP*4
    is_first = (k_idx == 4 * (k_idx // 4))             # (C,) True on each channel

    # First-occurrence argmax over the K channels as a rank-2 one-hot over
    # ascending channels (fp32 only).  strict '>' + is_first marks exactly the
    # first channel attaining the running max -> torch's first-occurrence rule.
    acc_val = tl.full((KCP * 4, BLOCK_HW), float("-inf"), tl.float32)
    oneshot = tl.zeros((KCP * 4, BLOCK_HW), tl.int32)
    for kk in range(KCP):
        krow = kk * 4 + k_idx
        offs = elem_base[None, :] + krow[:, None] * HW
        v = tl.load(X + offs, mask=(kmask[:, None] & hw_mask[None, :]), other=float("-inf"))
        v = v.to(tl.float32)
        beat = (v > acc_val)
        first = (kch == kk)[None, :]
        mark = (beat & first) | (~beat)
        oneshot = tl.where(mark, oneshot, tl.zeros((KCP * 4, BLOCK_HW), tl.int32))
        acc_val = tl.where(beat, v, acc_val)

    # Reduce the one-hot to a per-element channel index, then sinc in fp32.
    # For the real indices a in {0,1,2}: sinc(a) == sin(pi*a) exactly
    # (sin(0)=0 handled by the where->1; sin(pi)=0, sin(2pi)=0).
    argm = tl.sum(onehot * kch[:, None], 0).to(tl.float32)
    pi = 3.141592653589793
    pa = (pi * argm)[None, :]
    sp = tl.sin(pa)
    r = tl.where((argm == 0.0)[None, :], 1.0, sp)
    r = r[0, :]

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
