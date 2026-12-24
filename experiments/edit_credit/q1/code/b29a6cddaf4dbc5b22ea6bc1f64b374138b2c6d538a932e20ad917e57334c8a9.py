import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(Xp, Yp, Op,
                       B, S, I, H,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    X_base = Xp + b * S * I
    Y_base = Yp + b * I * H

    xb_ptrs = X_base + offs_m[:, None] * I + offs_k[None, :]
    yb_ptrs = Y_base + offs_k[:, None] * H + offs_n[None, :]

    mask_m = offs_m < S
    mask_n = offs_n < H
    mask_k = offs_k < I

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for _k in tl.range(0, tl.cdiv(I, BK)):
        a = tl.load(xb_ptrs, mask=(mask_m[:, None] & mask_k[None, :]) | (_k * BK >= I), other=0.0)
        bmat = tl.load(yb_ptrs, mask=(mask_k[:, None] & mask_n[None, :]) | (_k * BK >= I), other=0.0)
        acc += tl.dot(a, bmat)
        xb_ptrs += BK
        yb_ptrs += BK * H

    acc = acc * acc

    optrs = Op + b * S * H + offs_m[:, None] * H + offs_n[None, :]
    tl.store(optrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(x):
    return max(16, triton.next_power_of_2(x))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, S, I = x.shape
        H = y.shape[2]
        out = torch.empty((B, S, H), device=x.device, dtype=x.dtype)

        BM = _next_pow2(S)
        BN = _next_pow2(H)
        BK = _next_pow2(I)

        grid = (triton.cdiv(S, BM), triton.cdiv(H, BN), B)
        _bmm_square_kernel[grid](x, y, out, B, S, I, H,
                                 BM=BM, BN=BN, BK=BK)
        return out
