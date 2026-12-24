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


# ----------------------------- implicit-GEMM conv2d (stride 1) -----------------------------
# C[i, j] = sum_{c,kh,kw} X[n, c, h+kh-ph, w+kw-pw] * W[j, c, kh, kw]
# i = n*Hout + h ; j = co.  All shapes are runtime; only tile sizes are constexpr.
@triton.jit
def _conv2d_gemm_kernel(X, W, Bias, C,
                        N, C_in, H, Wd, Hout, Wout,
                        K_h, K_w, P_h, P_w, C_out,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        HAS_BIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < N * Hout
    mask_n = rn < C_out

    # output tile (m, k) -> input channel c and kernel tap (kh, kw)
    k_total = C_in * K_h * K_w
    c = rk // (K_h * K_w)
    r = rk % (K_h * K_w)
    kh = r // K_w
    kw = r % K_w

    n = rm // Hout
    h = rm % Hout
    ih = h + kh - P_h
    iw = (rm % Wout) + kw - P_w

    # gather A tile [BM, BK]: X[n, c, ih, iw]
    valid_a = mask_m[:, None] & (ih[:, None] >= 0) & (ih[:, None] < H) & \
              (iw[:, None] >= 0) & (iw[:, None] < Wd)
    a_ptrs = X + ((n * C_in + c[None, :]) * H + ih[:, None]) * Wd + iw[:, None]
    a = tl.load(a_ptrs, mask=valid_a, other=0.0)

    # gather B tile [BK, BN]: W[co, c, kh, kw] (contiguous row-major)
    valid_b = mask_n[None, :] & (iw[:, None] < Wd)
    b_ptrs = W + (rn[None, :] * C_in + c[:, None]) * (K_h * K_w) + kh[:, None] * K_w + kw[:, None]
    b = tl.load(b_ptrs, mask=valid_b, other=0.0)

    acc = tl.dot(a, b)

    if HAS_BIAS:
        bias = tl.load(Bias + rn, mask=mask_n, other=0.0)
        acc = acc + bias[None, :]

    mask_c = mask_m[:, None] & mask_n[None, :]
    c_ptrs = C + rm[:, None] * C_out + rn[None, :]
    tl.store(c_ptrs, acc, mask=mask_c)


def _conv2d(x, weight, bias, stride, padding):
    N_, C_in, H_, W_ = x.shape
    C_out, Cw, Kh, Kw = weight.shape
    P_h, P_w = padding[0], padding[1]
    Hout = (H_ + 2 * P_h - Kh) // stride + 1
    Wout = (W_ + 2 * P_w - Kw) // stride + 1
    M = N_ * Hout
    dev = x.device

    # contiguous channel-major [N, C_in, H, W]
    x = x.contiguous()
    w = weight.contiguous()

    c = torch.empty((M, C_out), device=dev, dtype=x.dtype)
    if bias is not None:
        bias = bias.contiguous()
    else:
        bias = torch.zeros(C_out, device=dev, dtype=x.dtype)

    BM = 64
    BN = 64
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(C_out, BN))
    _conv2d_gemm_kernel[grid](x, w, bias, c,
                              N_, C_in, H_, W_, Hout, Wout,
                              Kh, Kw, P_h, P_w, C_out,
                              BM, BN, BK, bias is not None,
                              num_warps=4)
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
