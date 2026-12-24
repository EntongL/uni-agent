import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_bias_kernel(
    A, W, CB, BIAS, OUT,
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

    # out[b, oc, t] = sum_{ic,k} w[ic,k] * a[b, ic, t+k] + cb + bias
    acc = tl.zeros((OUT_LEN,), dtype=A.dtype.element_ty)
    for k in tl.range(0, K):
        ak = tl.load(A + b * IC * WLEN + ic_idx[:, None] * WLEN + (t_idx[None, :] + k))
        wk = tl.load(W + oc * IC * K + ic_idx * K + k)  # [IC]
        acc += tl.sum(ak * wk[:, None], axis=0)
    acc += cb + bias
    tl.store(OUT + b * OC * OUT_LEN + oc * OUT_LEN + t_idx, acc)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, IC, WLEN = x.shape
        W = self.conv1d.weight
        OC = W.shape[0]
        K = W.shape[2]
        OUT_LEN = WLEN - K + 1

        a = self.softplus(x)  # nonlinear activation, computed host-side in fp32

        out = torch.empty((B, OC, OUT_LEN), device=x.device, dtype=x.dtype)
        grid = (B * OC,)
        _conv1d_bias_kernel[grid](
            a, W, self.conv1d.bias, self.bias, out,
            IC, OC, WLEN, K, OUT_LEN,
        )
        return out
