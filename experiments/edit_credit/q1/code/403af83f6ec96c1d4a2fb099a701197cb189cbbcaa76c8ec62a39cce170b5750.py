import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------- elementwise kernels -----------------------------
@triton.jit
def _relu_kernel(X, BLOCK_SIZE: tl.constexpr):
    x = tl.load(X)
    tl.store(X, tl.maximum(x, 0.0))


@triton.jit
def _clamp_kernel(X, C, BLOCK_SIZE: tl.constexpr):
    x = tl.load(X)
    tl.store(X, tl.minimum(x, C))


# ----------------------------- im2col gather (stride 1) -----------------------------
# COL[m, k] = X[n, c, h + kh - P_h, w + kw - P_w]
# m = n*Hout + h ; k = c*(K_h*K_w) + kh*K_w + kw
@triton.jit
def _im2col_kernel(X, COL,
                   N, C_in, H, Wd, Hout, Wout, K,
                   K_h, K_w, P_h, P_w,
                   BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rk = pid_k * BK + tl.arange(0, BK)

    mask_m = rm < N * Hout
    mask_k = rk < K

    n = rm // Hout
    h = rm % Hout
    w = rm % Wout

    kww = K_h * K_w
    c = rk // kww
    r = rk % kww
    kh = r // K_w
    kw = r % K_w

    ih = h + kh - P_h
    iw = w + kw - P_w

    valid = mask_m[:, None] & mask_k[None, :] & \
            (ih[:, None] >= 0) & (ih[:, None] < H) & \
            (iw[:, None] >= 0) & (iw[:, None] < Wd)

    a_ptrs = X + ((n * C_in + c[None, :]) * H + ih[:, None]) * Wd + iw[:, None]
    a = tl.load(a_ptrs, mask=valid, other=0.0)

    dst = COL + rm[:, None] * K + rk[None, :]
    tl.store(dst, a, mask=valid)


# ----------------------------- GEMM: C = COL @ W2 -----------------------------
# COL: [M, K] contiguous ; W2: [K, C_out] contiguous ; C: [M, C_out]
@triton.jit
def _gemm_kernel(A, B, C, M, N, K,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N
    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            mask_k = (k + rk) < K
            a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _conv2d(x, weight, bias, stride, padding):
    N_, C_in, H_, W_ = x.shape
    C_out, Cw, Kh, Kw = weight.shape
    P_h, P_w = padding[0], padding[1]
    Hout = (H_ + 2 * P_h - Kh) // stride + 1
    Wout = (W_ + 2 * P_w - Kw) // stride + 1
    K = Cw * Kh * Kw
    M = N_ * Hout * Wout
    dev = x.device

    x = x.contiguous()
    w = weight.contiguous()
    col = torch.empty((M, K), device=dev, dtype=x.dtype)

    BM = 32
    BK = 32
    _im2col_kernel[(triton.cdiv(M, BM), triton.cdiv(K, BK))](
        x, col, N_, C_in, H_, W_, Hout, Wout, K,
        Kh, Kw, P_h, P_w, BM, BK, num_warps=4)

    # W2[k, co] = weight.permute(1, 2, 3, 0)  (c, kh, kw, co)
    w2 = weight.permute(1, 2, 3, 0).contiguous()

    c = torch.empty((M, C_out), device=dev, dtype=x.dtype)
    gBM = 64
    gBN = 64
    gBK = 32
    EVEN_K = (K % gBK == 0)
    _gemm_kernel[(triton.cdiv(M, gBM), triton.cdiv(C_out, gBN))](
        col, w2, c, M, C_out, K, gBM, gBN, gBK, EVEN_K, num_warps=4)

    if bias is not None:
        c = c + bias
    return c.view(N_, C_out, Hout, Wout)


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
        _relu_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c2.weight, self.c2.bias, 1, pad)
        _relu_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c3.weight, self.c3.bias, 1, pad)
        _relu_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        x = _conv2d(x, self.c4.weight, self.c4.bias, 1, pad)
        _relu_kernel[(x.numel(),)](x, BLOCK_SIZE=1024)
        _clamp_kernel[(x.numel(),)](x, 0.5, BLOCK_SIZE=1024)
        return x
