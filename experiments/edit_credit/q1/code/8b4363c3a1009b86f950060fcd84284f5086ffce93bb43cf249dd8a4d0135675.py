import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# One output channel per program. x already has erf applied (torch side).
# Gather x[b, ic, pos] as a (C_in, W_tile) tile, dot with w[oid, ic, k].
@triton.jit
def _erf_conv1d_bias(
    x_ptr,          # (B, C_in, W)
    w_ptr,          # (C_out, C_in, K)
    cbias_ptr,      # (C_out,)  conv bias
    abias_ptr,      # (C_out, 1) extra bias
    out_ptr,        # (B, C_out, W_out)
    B, C_in, W, C_out, K, W_out,
    stride, padding,
    W_tile: tl.constexpr,
):
    pid = tl.program_id(0)          # batch
    oid = tl.program_id(1)          # output channel

    # weights for this output channel: (C_in, K)
    ic = tl.arange(0, 32)
    kk = tl.arange(0, 32)
    wk = kk[None, :] - (K - 1) // 2
    w_mask = (ic[:, None] < C_in) & (kk[None, :] < K)
    w = tl.load(w_ptr + (oid * C_in + ic[:, None]) * K + kk[None, :],
                mask=w_mask, other=0.0)

    cbias = tl.load(cbias_ptr + oid)
    abias = tl.load(abias_ptr + oid)

    # x tile: (C_in, W_tile) ; x[b, ic, pos] = x_ptr + (b*C_in + ic)*W + pos
    xt = x_ptr + ic[:, None] * W
    for wn0 in tl.range(0, W_out, W_tile):
        wpos = wn0 + tl.arange(0, W_tile)
        w_ok = wpos < W_out
        base = wpos * stride + padding

        pos = base[None, :] + wk[:, None]          # (C_in, W_tile)
        pos_ok = (pos >= 0) & (pos < W) & (kk[:, None] < K) & w_ok[None, :]

        x = tl.load(xt + pos, mask=pos_ok, other=0.0)   # (C_in, W_tile)
        acc = tl.sum(x * w[:, None, :], axis=0)         # (W_tile,)
        val = acc + cbias + abias
        tl.store(out_ptr + (pid * C_out + oid) * W_out + wpos, val, mask=w_ok)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self._out_channels
        K = self._kernel_size
        stride = self._stride
        padding = self._padding
        W_out = (W + 2 * padding - K) // stride + 1

        x = torch.erf(x)  # exact erf on torch side; conv in Triton

        weight = self.conv1d.weight.detach()   # (C_out, C_in, K)
        conv_bias = self.conv1d.bias.detach()  # (C_out,)
        add_bias = self.bias.detach()          # (C_out, 1)

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        grid = (B, C_out)
        _erf_conv1d_bias[grid](
            x, weight, conv_bias, add_bias, out,
            B, C_in, W, C_out, K, W_out,
            stride, padding,
            W_tile=64,
        )
        return out
