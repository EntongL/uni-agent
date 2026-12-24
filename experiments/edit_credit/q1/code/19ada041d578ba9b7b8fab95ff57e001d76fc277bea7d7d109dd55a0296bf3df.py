import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------- Triton kernels -----------------------------
@triton.jit
def _relu_inplace_kernel(X, BLOCK_SIZE: tl.constexpr):
    x = tl.load(X)
    tl.store(X, tl.maximum(x, 0.0))


@triton.jit
def _clamp_kernel(X, C, BLOCK_SIZE: tl.constexpr):
    x = tl.load(X)
    tl.store(X, tl.minimum(x, C))


@triton.jit
def _im2col_kernel(X, COL,
                   Wp, Wout,
                   KH: tl.constexpr, KW: tl.constexpr,
                   PH: tl.constexpr, PW: tl.constexpr,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK + tl.arange(0, BLOCK)
    offs_k = tl.arange(0, KH * KW)
    kHW = offs_k // KW
    kWW = offs_k % KW
    h = offs_m % Wout
    h_in = h + PH - kHW
    w = offs_m % Wp
    w_in = w + PW - kWW
    valid = (offs_m < Wp) & (h_in >= 0) & (h_in < KH) & (w_in >= 0) & (w_in < KW)
    base = X + offs_m[:, None] * (KH * KW)
    val = tl.load(base + h_in[None, :] * Wp + w_in[None, :],
                  mask=valid[:, None], other=0.0)
    tl.store(COL + offs_m[:, None] * (KH * KW) + offs_k[None, :], val,
             mask=valid[:, None])


@triton.jit
def _gemm_kernel(A, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 EVEN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mask_m = rm < M
    mask_n = rn < N
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if EVEN:
        for _ in range(0, K, BK):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
    else:
        for k in range(0, K, BK):
            mask_k = (k + rk) < K
            a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=mask)


# ----------------------------- helper -----------------------------
def _conv2d_im2col(x, weight, bias, stride, padding):
    N_, C_, H_, W_ = x.shape
    Co, Cw, Kh, Kw = weight.shape
    Hout = (H_ + 2 * padding[0] - Kh) // stride + 1
    Wout = (W_ + 2 * padding[1] - Kw) // stride + 1
    K = Cw * Kh * Kw
    KHW = Kh * Kw
    M = N_ * Hout * Wout
    dev = x.device

    xp = F.pad(x, [padding[1], padding[1], padding[0], padding[0]])
    Np, Cp, Hp, Wp = xp.shape

    col = torch.empty((M, K), device=dev, dtype=x.dtype)
    BLOCK = 256
    grid = (triton.cdiv(M, BLOCK),)
    _im2col_kernel[grid](xp, col, Wp, Wout, Kh, Kw,
                         padding[0], padding[1], BLOCK, num_warps=4)

    # W2[K, Co] : row k = (c, kh, kw), col co
    w2 = weight.permute(1, 2, 3, 0).contiguous().view(K, Co)

    c = torch.empty((M, Co), device=dev, dtype=x.dtype)
    BM = min(64, triton.next_power_of_2(M))
    BN = min(64, triton.next_power_of_2(Co))
    BK = min(64, triton.next_power_of_2(K))
    EVEN = (K % BK == 0) and (M % BM == 0) and (Co % BN == 0)
    grid2 = (triton.cdiv(M, BM), triton.cdiv(Co, BN))
    _gemm_kernel[grid2](col, w2, c, M, Co, K, BM, BN, BK, EVEN, num_warps=4)

    if bias is not None:
        c = c + bias

    return c.view(N_, Co, Hout, Wout)


def _conv2d(x, weight, bias, stride, padding):
    if stride == 1 and padding[0] == 1 and padding[1] == 1 and \
            weight.shape[2] == 3 and weight.shape[3] == 3:
        return _conv2d_im2col(x, weight, bias, stride, padding)
    return F.conv2d(x, weight, bias, stride, padding)


# ----------------------------- model -----------------------------
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, layer_config):
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, out_channels, kernel_size,
                            stride=stride, padding=padding)
        self.c2 = nn.Conv2d(out_channels, out_channels, kernel_size,
                            stride=1, padding=padding)
        self.c3 = nn.Conv2d(out_channels, out_channels, kernel_size,
                            stride=1, padding=padding)
        self.c4 = nn.Conv2d(out_channels, out_channels, kernel_size,
                            stride=1, padding=padding)

    def forward(self, x):
        pad = (self.c1.padding[1], self.c1.padding[0])
        st = self.c1.stride[0]
        x = _conv2d(x, self.c1.weight, self.c1.bias, st, pad)
        _relu_inplace_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c2.weight, self.c2.bias, 1, pad)
        _relu_inplace_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c3.weight, self.c3.bias, 1, pad)
        _relu_inplace_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c4.weight, self.c4.bias, 1, pad)
        _relu_inplace_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        _clamp_kernel[(x.numel(),)](x, 0.5, BLOCK_SIZE=1024)
        return x
