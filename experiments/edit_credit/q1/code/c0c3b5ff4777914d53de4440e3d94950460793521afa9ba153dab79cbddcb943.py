import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    x_ptr, out_ptr,
    N, C, L, OL,
    KS: tl.constexpr, S, P,
    COUNT_INCLUDE_PAD: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_o = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    base = x_ptr + (b * C + c) * L

    offs_o = pid_o * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_o = offs_o < OL

    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(KS):
        pos = offs_o * S + (k - P)
        m = mask_o & (pos >= 0) & (pos < L)
        src = tl.load(base + pos, mask=m, other=0.0)
        val = tl.math.rsqrt(tl.abs(src) + 1e-5)
        acc += tl.where(m, val, 0.0)

    if COUNT_INCLUDE_PAD:
        # AvgPool1d default: denominator is the full padded window size (KS),
        # pad slots contribute 0 to numerator but are counted in denominator.
        denom = KS
    else:
        denom_acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)
        for k in tl.static_range(KS):
            pos = offs_o * S + (k - P)
            m = mask_o & (pos >= 0) & (pos < L)
            denom_acc += tl.where(m, 1.0, 0.0)
        denom = denom_acc

    res = acc / denom
    obase = out_ptr + (b * C + c) * OL
    tl.store(obase + offs_o, res, mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, L = x.shape
        KS = self.kernel_size
        S = self.stride
        P = self.padding
        OL = (L + 2 * P - KS) // S + 1

        out = torch.empty((N, C, OL), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        grid = (N * C, triton.cdiv(OL, BLOCK_L))
        _rsqrt_avgpool1d_kernel[grid](
            x, out, N, C, L, OL, KS, S, P,
            COUNT_INCLUDE_PAD=True,
            BLOCK_L=BLOCK_L,
        )
        return out
