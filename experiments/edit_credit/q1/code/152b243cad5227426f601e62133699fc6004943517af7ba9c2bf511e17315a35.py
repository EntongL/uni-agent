import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_row_kernel(
    X, Y,
    C, L, L_out,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BN: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_row // C
    c = pid_row % C

    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < L_out

    rowbase = (m * C + c) * L
    acc = tl.zeros((BN,), dtype=Y.dtype.element_ty)
    cnt = tl.zeros((BN,), dtype=Y.dtype.element_ty)
    one = 1.0

    K: tl.constexpr = KERNEL_SIZE
    for k in tl.static_range(K):
        col = offs_n * STRIDE - PAD + k
        inwin = (col >= 0) & (col < L) & nmask
        safe_col = tl.maximum(col, 0)
        safe_col = tl.minimum(safe_col, L - 1)
        val = tl.load(X + rowbase + safe_col, mask=inwin, other=0.0)
        r = tl.math.rsqrt(tl.abs(val) + 1e-5)
        acc += r * tl.where(inwin, one, 0.0)
        cnt += tl.where(inwin, one, 0.0)

    cnt_safe = tl.maximum(cnt, 1.0)
    out = acc / cnt_safe

    yrowbase = (m * C + c) * L_out
    tl.store(Y + yrowbase + offs_n, out, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int = 3, stride: int = 2, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        P = self.padding
        L_out = (L + 2 * P - K) // S + 1
        out = torch.empty((M, C, L_out), dtype=x.dtype, device=x.device)

        BN = 64
        grid = (M * C, triton.cdiv(L_out, BN))
        _rsqrt_avgpool1d_row_kernel[grid](
            x, out, C, L, L_out,
            KERNEL_SIZE=K, STRIDE=S, PAD=P,
            BN=BN,
        )
        return out
