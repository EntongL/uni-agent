import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(X, S, C, L, BLOCK_C: tl.constexpr):
    n = tl.program_id(0)
    l = tl.program_id(1)
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    off = (n * C + c) * L + l
    x = tl.load(X + off, mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(S + off, y, mask=mask)


@triton.jit
def _conv1d_bias_kernel(S, W, B, BIAS, OUT, OC, C, L, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = OC * L
    for i in tl.range(pid, total, num):
        oc = i // L
        l = i - oc * L
        k = tl.arange(0, BLOCK_K)
        c = tl.arange(0, BLOCK_K)
        w = tl.load(W + (oc * C + c) * L + k)
        base = S + (c * L + l + k)
        s = tl.load(base, mask=(l + k >= 0) & (l + k < L), other=0.0)
        acc = tl.sum(s * w, axis=0)
        bias1 = tl.load(B + oc)
        bias2 = tl.load(BIAS + oc)
        out = acc + bias1 + bias2
        tl.store(OUT + (oc * L + l), out)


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
        bias = bias.view(OC)

        # Softplus: one program per (n, l), vectorized over C.
        soft = torch.empty((N, C, L), device=x.device, dtype=x.dtype)
        _softplus_kernel[(N, L)](x, soft, C, L, BLOCK_C=max(triton.next_power_of_2(C), 1))

        # Conv1d: one program per (n, oc, l). Softplus is per-batch, so run a
        # fixed grid of 256 programs over all n, looping the (oc, l) tiles.
        out = torch.empty((N, OC, L), device=x.device, dtype=x.dtype)
        for n in range(N):
            _conv1d_bias_kernel[(256,)](soft[n], w, b, bias, out[n], OC, C, L,
                                        BLOCK_K=max(triton.next_power_of_2(K), 1))
        return out
