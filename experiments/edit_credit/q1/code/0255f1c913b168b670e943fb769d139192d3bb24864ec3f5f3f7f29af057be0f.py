import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, S, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    l = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)
    mask = c < X.shape[1]
    x = tl.load(X + (n * X.shape[1] + l) * X.shape[2] + c * X.shape[2], mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(S + (n * S.shape[1] + l) * S.shape[2] + c * S.shape[2], y, mask=mask)


@triton.jit
def _conv1d_bias_kernel(S, W, B, BIAS, OUT, L, BLOCK_K: tl.constexpr):
    n = tl.program_id(0)
    oc = tl.program_id(1)
    l = tl.program_id(2)
    k = tl.arange(0, BLOCK_K)
    c = tl.arange(0, BLOCK_K)
    w = tl.load(W + (oc * W.shape[1] + c) * W.shape[2] + k)
    base = S + (n * S.shape[1] + c) * L + l + k
    s = tl.load(base, mask=(l + k >= 0) & (l + k < L), other=0.0)
    acc = tl.sum(s * w, axis=0)
    bias1 = tl.load(B + oc)
    bias2 = tl.load(BIAS + oc * BIAS.shape[1])
    out = acc + bias1 + bias2
    tl.store(OUT + (n * OUT.shape[1] + oc) * L + l, out)


def _contig(t):
    return t if t.is_contiguous() else t.contiguous()


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C, L = x.shape
        K = self.conv1d.weight.shape[2]
        OC = self.conv1d.weight.shape[0]

        # PyTorch fallback if anything is unexpectedly non-contiguous.
        if not (x.is_contiguous() and self.conv1d.weight.is_contiguous()
                and self.conv1d.bias.is_contiguous() and self.bias.is_contiguous()):
            xx = self.softplus(x)
            xx = F.conv1d(xx, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)
            return xx + self.bias

        x = _contig(x)
        w = _contig(self.conv1d.weight)
        b = _contig(self.conv1d.bias)
        bias = _contig(self.bias)

        soft = torch.empty((N, C, L), device=x.device, dtype=x.dtype)
        out = torch.empty((N, OC, L), device=x.device, dtype=x.dtype)

        _softplus_kernel[(N, L)](x, soft, BLOCK_C=max(triton.next_power_of_2(C), 1))
        _conv1d_bias_kernel[(N, OC, L)](soft, w, b, bias, out, L,
                                        BLOCK_K=max(triton.next_power_of_2(K), 1))
        return out
