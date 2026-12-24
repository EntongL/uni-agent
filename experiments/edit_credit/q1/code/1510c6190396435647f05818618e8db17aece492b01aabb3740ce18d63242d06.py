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


# ----------------------------- conv2d as elementwise masked reduction (stride 1) -----------------------------
# One program computes one output element:
#   C[co, n, h, w] = sum_{c,kh,kw} X[n, c, h+kh-P_h, w+kw-P_w] * W[co, c, kh, kw] + bias[co]
# X: [N, C_in, H, W] contiguous ; W: [C_out, C_in, K_h, K_w] contiguous ; C: [N, C_out, H, W]
@triton.jit
def _conv2d_reduce_kernel(X, W, Bias, C,
                          N, C_in, H, Wd, Hout, Wout, C_out,
                          K_h, K_w, P_h, P_w,
                          HAS_BIAS: tl.constexpr):
    pid = tl.program_id(0)
    co = pid // (N * Hout * Wout)
    rem = pid % (N * Hout * Wout)
    n = rem // (Hout * Wout)
    hw = rem % (Hout * Wout)
    h = hw // Wout
    w = hw % Wout

    rc = tl.arange(0, C_in)
    rk = tl.arange(0, K_h * K_w)
    kh = rk // K_w
    kw = rk % K_w
    ih = h + kh - P_h
    iw = w + kw - P_w
    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < Wd)

    x_ptrs = X + ((n * C_in + rc[:, None]) * H + ih[None, :]) * Wd + iw[None, :]
    x = tl.load(x_ptrs, mask=valid[None, :], other=0.0)

    w_ptrs = W + (co * C_in + rc[:, None]) * (K_h * K_w) + rk[None, :]
    wt = tl.load(w_ptrs)

    acc = tl.sum(x * wt, 0)
    if HAS_BIAS:
        acc += tl.load(Bias + co)
    tl.store(C + ((n * C_out + co) * Hout + h) * Wout + w, acc)


def _conv2d(x, weight, bias, stride, padding):
    N_, C_in, H_, W_ = x.shape
    C_out, Cw, Kh, Kw = weight.shape
    P_h, P_w = padding[0], padding[1]
    Hout = (H_ + 2 * P_h - Kh) // stride + 1
    Wout = (W_ + 2 * P_w - Kw) // stride + 1
    dev = x.device

    x = x.contiguous()
    w = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    else:
        bias = torch.zeros(C_out, device=dev, dtype=x.dtype)

    c = torch.empty((N_, C_out, Hout, Wout), device=dev, dtype=x.dtype)
    grid = (N_ * C_out * Hout * Wout,)
    _conv2d_reduce_kernel[grid](x, w, bias, c,
                                N_, C_in, H_, W_, Hout, Wout, C_out,
                                Kh, Kw, P_h, P_w,
                                bias is not None, num_warps=4)
    return c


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
