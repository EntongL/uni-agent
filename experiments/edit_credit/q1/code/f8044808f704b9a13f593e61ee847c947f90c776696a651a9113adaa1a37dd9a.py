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
def _conv1d_bias_kernel(S, W, B, BIAS, OUT, OC, C, L, BIAS_C,
                        WS_OC, WS_C, WS_K, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = OC * L
    for i in tl.range(pid, total, num):
        oc = i // L
        l = i - oc * L
        k = tl.arange(0, BLOCK_K)
        c = tl.arange(0, BLOCK_K)
        w = tl.load(W + oc * WS_OC + c * WS_C + k * WS_K)
        base = S + (c * L + l + k)
        s = tl.load(base, mask=(l + k >= 0) & (l + k < L), other=0.0)
        acc = tl.sum(s * w, axis=0)
        bias1 = tl.load(B + oc)
        bc = tl.arange(0, BLOCK_K)
        bval = tl.load(BIAS + oc * BIAS_C + bc, mask=bc < BIAS_C, other=0.0)
        bias2 = tl.sum(bval, axis=0)
        out = acc + bias1 + bias2
        tl.store(OUT + (oc * L + l), out)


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
        bias_shape = self.bias.shape
        bias_c = int(torch.numel(self.bias)) // OC if OC else 0

        # The input must be contiguous for the flat indexing; otherwise fall back.
        if not x.is_contiguous():
            xx = self.softplus(x)
            xx = F.conv1d(xx, self.conv1d.weight, self.conv1d.bias, stride=1, padding=0)
            return xx + self.bias

        x = x.contiguous()
        w = self.conv1d.weight
        ws_oc, ws_c, ws_k = w.stride()
        b = self.conv1d.bias
        if not b.is_contiguous():
            b = b.contiguous()
        bias = self.bias
        if not bias.is_contiguous():
            bias = bias.contiguous()

        soft = torch.empty((N, C, L), device=x.device, dtype=x.dtype)
        out = torch.empty((N, OC, L), device=x.device, dtype=x.dtype)

        _softplus_kernel[(N, L)](x, soft, C, L, BLOCK_C=max(triton.next_power_of_2(C), 1))

        for n in range(N):
            _conv1d_bias_kernel[(256,)](
                soft[n], w, b, bias, out[n], OC, C, L, bias_c,
                ws_oc, ws_c, ws_k, BLOCK_K=max(triton.next_power_of_2(K), 1))
        return out
