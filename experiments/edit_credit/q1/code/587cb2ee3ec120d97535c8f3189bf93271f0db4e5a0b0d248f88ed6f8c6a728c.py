import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_gelu_kernel(
    in_ptr,
    out_ptr,
    NC,          # N*C = total number of channels across batch (M)
    L,           # input length (T)
    LO,          # output length (T // S)
    KS,          # pool kernel size (K)
    S,           # stride
    SQRT2_OVER_SQRTPI,
    LOG2E,
    BLOCK_OUT: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)

    o_base = pid_o * BLOCK_OUT
    offs_o = o_base + tl.arange(0, BLOCK_OUT)
    offs_o = tl.max_contiguous(tl.multiple_of(offs_o, BLOCK_OUT), BLOCK_OUT)

    in_base = in_ptr + pid_n * L
    out_base = out_ptr + pid_n * LO

    # valid output positions
    out_valid = offs_o < LO

    # source element 0 and element 1 indices
    i0 = offs_o * S
    i1 = i0 + 1

    in0_valid = out_valid & (i0 < L)
    in1_valid = out_valid & (i1 < L)

    v0 = tl.load(in_base + i0, mask=in0_valid, other=0.0)
    v1 = tl.load(in_base + i1, mask=in1_valid, other=0.0)

    count = (in0_valid.to(tl.float32) + in1_valid.to(tl.float32)).to(tl.float32)
    mean = (v0 + v1) / count

    # GELU exact tanh approximation (PyTorch nn.GELU default)
    mean_f = mean.to(tl.float32)
    x0 = mean_f * SQRT2_OVER_SQRTPI
    z = x0 * (1.0 + LOG2E * x0 * x0)
    # tanh via exp
    e2 = tl.exp(-2.0 * z)
    denom = 1.0 + e2
    tanh_val = (1.0 - e2) / denom
    g = 0.5 * mean_f * (1.0 + tanh_val)

    g = g.to(out_ptr.dtype.element_ty)
    tl.store(out_base + offs_o, g, mask=out_valid)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel_size = 2
        self.stride = 2

    def forward(self, x):
        x = x.contiguous()
        dev = x.device
        N, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        LO = (L - K) // S + 1
        NC = N * C

        M = N * C * L
        if M == 0:
            return torch.empty((N, C, LO), device=dev, dtype=x.dtype)

        SQRT2_OVER_SQRTPI = (2.0 ** 0.5) / (3.141592653589793 ** 0.5)
        LOG2E = 1.4426950408889634

        BLOCK_OUT = 32
        while (BLOCK_OUT * 4) < L and BLOCK_OUT < 2048:
            BLOCK_OUT *= 2

        grid = (NC, triton.cdiv(LO, BLOCK_OUT))
        out = torch.empty((N, C, LO), device=dev, dtype=x.dtype)

        _avgpool_gelu_kernel[grid](
            x, out,
            NC, L, LO, K, S,
            SQRT2_OVER_SQRTPI, LOG2E,
            BLOCK_OUT=BLOCK_OUT,
        )
        return out
