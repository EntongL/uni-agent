import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    C, OL, S,
    KS, STRIDE, PAD, DIL,
    BLOCK_C: tl.constexpr,
    BLOCK_KS: tl.constexpr,
):
    b = tl.program_id(0)
    ob = tl.program_id(1)

    for c in tl.range(0, C, BLOCK_C):
        cc = c + tl.arange(0, BLOCK_C)  # [BLOCK_C]
        obase = b * (C * OL) + cc * OL  # [BLOCK_C]
        xbase = b * (S * C) + cc * S    # [BLOCK_C]
        best = tl.full([BLOCK_C], float("-inf"), tl.float32)
        for o in tl.range(0, OL):
            lo = ob + o * BLOCK_C
            basep = lo * STRIDE - PAD   # scalar
            for j in tl.range(0, BLOCK_KS):
                p = basep + j * DIL
                valid = (j < KS) & (p >= 0) & (p < S)
                x = tl.sqrt(tl.load(X + xbase + p, mask=valid, other=0.0))
                m = tl.where(valid, x, float("-inf"))
                best = tl.maximum(best, m)
            tl.store(OUT + obase + lo, best)
            best = tl.full([BLOCK_C], float("-inf"), tl.float32)


def _maxpool1d_out_size(L, kernel_size, stride, padding, dilation):
    # ceil mode = False
    effective = dilation * (kernel_size - 1) + 1
    return (L + 2 * padding - effective) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        S = L
        OL = _maxpool1d_out_size(L, self.kernel_size, self.stride, self.padding, self.dilation)
        out = torch.empty((B, C, OL), dtype=x.dtype, device=x.device)
        BLOCK_C = 16
        KS = self.kernel_size
        BLOCK_KS = triton.next_power_of_2(KS)
        grid = (B, triton.cdiv(OL, BLOCK_C))
        _sqrt_maxpool1d_kernel[grid](
            x, out,
            C, OL, S,
            KS, self.stride, self.padding, self.dilation,
            BLOCK_C=BLOCK_C,
            BLOCK_KS=BLOCK_KS,
        )
        return out
