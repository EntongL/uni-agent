import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_avgpool1d_kernel(
    X, OUT,
    C, L, N,          # input/output dims
    lambd,            # hardshrink lambda
    KS,               # kernel size
    S,                # stride
    BLOCK_C: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    l_off = pid_l * S + tl.arange(0, BLOCK_L)
    c_mask = c_off < C
    l_mask = l_off < N
    valid = c_mask & l_mask

    base = X + (pid_b * C) * L
    obase = OUT + (pid_b * C) * N

    # For each output row l, average hardshrink(x) over window [l*S, l*S+KS).
    # Sum over the KS neighbor positions (small unrolled loop, KS constexpr).
    out = tl.zeros((BLOCK_C, BLOCK_L), dtype=X.dtype.element_ty)
    for k in tl.static_range(KS):
        loff = pid_l * S + k + tl.arange(0, BLOCK_L)
        lm = loff < L
        m = c_mask[:, None] & lm[None, :]
        x = tl.load(base + c_off[:, None] * L + loff[None, :], mask=m, other=0.0)
        x = tl.where(tl.abs(x) > lambd, x, 0.0)
        out += x

    out = out / KS
    tl.store(obase + c_off[:, None] * N + l_off[None, :], out, mask=valid)


def _run(x, lambd, kernel_size, stride):
    x = x.contiguous()
    B, C, L = x.shape
    N = (L - kernel_size) // stride + 1
    out = torch.empty((B, C, N), dtype=x.dtype, device=x.device)

    BLOCK_C = 32
    BLOCK_L = 32
    grid = (triton.cdiv(C, BLOCK_C), B, triton.cdiv(N, BLOCK_L))
    _hs_avgpool1d_kernel[grid](
        x, out,
        C, L, N,
        lambd,
        kernel_size,
        stride,
        BLOCK_C=BLOCK_C,
        BLOCK_L=BLOCK_L,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.lambd = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        return _run(x, self.lambd, self.kernel_size, self.stride)
