import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_avgpool1d_kernel(
    X, Y,
    M, C, L, L_out,
    KERNEL_SIZE: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BM: tl.constexpr, BC: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_c = pid_c * BC + tl.arange(0, BC)
    offs_n = pid_n * BN + tl.arange(0, BN)

    x_ptr = X + (offs_m[:, None, None] * C + offs_c[None, :, None]) * L

    acc = tl.zeros((BM, BC, BN), dtype=Y.dtype.element_ty)
    cnt = tl.zeros((BM, BC, BN), dtype=Y.dtype.element_ty)

    K: tl.constexpr = KERNEL_SIZE
    one = 1.0
    for k in tl.static_range(K):
        col = (pid_n * BN + offs_n[None, None, :]) * STRIDE - PAD + k
        inwin = (col >= 0) & (col < L)
        m3 = inwin & (offs_m[:, None, None] < M) & (offs_c[None, :, None] < C)
        val = tl.load(x_ptr + col[None, None, :], mask=m3, other=0.0)
        r = tl.math.rsqrt(tl.abs(val) + 1e-5)
        acc += r * tl.where(inwin, one, 0.0).to(Y.dtype.element_ty)
        cnt += tl.where(inwin, one, 0.0).to(Y.dtype.element_ty)

    out = acc / cnt

    y_ptr = Y + (offs_m[:, None, None] * C + offs_c[None, :, None]) * L_out + offs_n[None, None, :]
    ymask = (offs_m[:, None, None] < M) & (offs_c[None, :, None] < C) & (offs_n[None, None, :] < L_out)
    tl.store(y_ptr, out, mask=ymask)


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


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

        BM = min(_next_pow2(M), 128)
        BC = min(_next_pow2(C), 64)
        BN = 64

        grid = (triton.cdiv(M, BM), triton.cdiv(C, BC), triton.cdiv(L_out, BN))
        _rsqrt_avgpool1d_kernel[grid](
            x, out, M, C, L, L_out,
            KERNEL_SIZE=K, STRIDE=S, PAD=P,
            BM=BM, BC=BC, BN=BN,
        )
        return out
