import torch
import torch.nn as nn
import triton
import triton.language as tl


# ln(2) expressed in base-2 so we only need exp2: softplus(x) = x + ln(1 + exp(-x))
# ln(1 + exp(-x)) = ln2 + ln(1 + exp2(-x*log2e)) = ln2 + ln1p(-x*log2e - 1)
# ln1p(u) = -log2(1 - u) / log2e
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _softplus_kernel(X, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    u = -x * _LOG2E - 1.0          # = ln(1 + exp(-x)) - ln2
    sp = x + _LN2 - tl.log2(1.0 - u) * _LOG2E
    tl.store(Out + offs, sp, mask=mask)


@triton.jit
def _conv1d_bias_kernel(X, W, CBIAS, OB, Y,
                        C_in, C_out, Wd, K,
                        BLOCK_W: tl.constexpr, BLOCK_C: tl.constexpr, K_T: tl.constexpr):
    # one program computes a BLOCK_W x BLOCK_C tile of the output feature map
    p_w = tl.program_id(0)
    p_c = tl.program_id(1)
    b = tl.program_id(2)

    w = p_w * BLOCK_W + tl.arange(0, BLOCK_W)
    c = p_c * BLOCK_C + tl.arange(0, BLOCK_C)
    k = tl.arange(0, K_T)

    mask_w = w < Wd
    mask_c = c < C_out
    mask_k = k < K
    mask_wc = mask_w[:, None] & mask_c[None, :]

    acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=X.dtype.element_ty)
    for ci in range(C_in):
        xbase = ((b * C_in + ci) * Wd)
        for t in range(K):
            w_in = w - t
            mask_x = (w_in >= 0) & (w_in < Wd)
            xv = tl.load(X + (xbase + w_in)[None, :],
                         mask=mask_x[None, :], other=0.0)
            wv = tl.load(W + ((c * K + (ci * K + t))[:, None] + k[None, :]),
                         mask=mask_k[None, :], other=0.0)
            acc += tl.sum(xv[:, None, :] * wv[None, :, :], axis=2)

    cb = tl.load(CBIAS + c, mask=mask_c, other=0.0)
    ob = tl.load(OB + c, mask=mask_c, other=0.0)
    acc = acc + (cb + ob)[None, :]

    ybase = ((b * C_out + c[None, :]) * Wd + w[:, None])
    tl.store(Y + ybase, acc, mask=mask_wc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, Wd = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        Wd_out = Wd - K + 1
        x = x.contiguous()

        # ---- stage 1: softplus ----
        sp = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SP = 1024
        grid_sp = (triton.cdiv(n_elements, BLOCK_SP),)
        _softplus_kernel[grid_sp](x, sp, n_elements, BLOCK_SIZE=BLOCK_SP)

        # ---- stage 2: conv1d + add bias ----
        y = torch.empty((B, C_out, Wd_out), device=x.device, dtype=x.dtype)
        BLOCK_W = 32
        BLOCK_C = 16
        K_T = triton.next_power_of_2(K)
        grid = (triton.cdiv(Wd_out, BLOCK_W),
                triton.cdiv(C_out, BLOCK_C),
                B)
        _conv1d_bias_kernel[grid](sp, self.conv1d.weight, self.conv1d.bias,
                                  self.bias, y,
                                  C_in, C_out, Wd, K,
                                  BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, K_T=K_T)
        return y
