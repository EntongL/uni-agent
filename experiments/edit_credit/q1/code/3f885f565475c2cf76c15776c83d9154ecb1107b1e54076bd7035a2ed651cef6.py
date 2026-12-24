import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    X, W, CB, BIAS, OUT,
    IC: tl.constexpr, OC: tl.constexpr, WLEN: tl.constexpr,
    K: tl.constexpr, OUT_LEN: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // OC
    oc = pid % OC

    ic_idx = tl.arange(0, IC)
    t_idx = tl.arange(0, OUT_LEN)
    k_idx = tl.arange(0, K)

    # weight[oc, ic, k] -> [IC, K]
    w = tl.load(W + oc * IC * K + ic_idx[:, None] * K + k_idx[None, :])
    cb = tl.load(CB + oc)
    bias = tl.load(BIAS + oc)

    # out[b, oc, t] = sum_{ic,k} w[ic,k] * softplus(x[b, ic, t+k]) + cb + bias
    # softplus(z) = log(1 + exp(z)); numerically stable form, no log1p needed.
    acc = tl.zeros((OUT_LEN,), dtype=X.dtype.element_ty)
    for k in tl.range(0, K):
        xk = tl.load(X + b * IC * WLEN + ic_idx[:, None] * WLEN + (t_idx[None, :] + k))
        sp = tl.where(xk > 20.0, xk, tl.log(1.0 + tl.exp(xk)))
        wk = tl.load(W + oc * IC * K + ic_idx * K + k)  # [IC]
        acc += tl.sum(sp * wk[:, None], axis=0)
    acc += cb + bias
    tl.store(OUT + b * OC * OUT_LEN + oc * OUT_LEN + t_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        self.bias_conv = nn.Parameter(torch.empty(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, WLEN = x.shape
        OC = self.out_channels
        K = self.kernel_size
        OUT_LEN = WLEN - K + 1
        out = torch.empty((B, OC, OUT_LEN), device=x.device, dtype=x.dtype)
        grid = (B * OC,)
        _softplus_conv1d_bias_kernel[grid](
            x, self.weight, self.bias_conv, self.bias, out,
            IC, OC, WLEN, K, OUT_LEN,
        )
        return out
