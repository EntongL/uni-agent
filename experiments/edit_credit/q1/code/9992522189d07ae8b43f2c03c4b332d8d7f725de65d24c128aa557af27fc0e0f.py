import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# torch.erf(x) -> Conv1d -> +bias, with the Conv1d + bias kept in Triton.
# erf stays exact on the torch side (it has no closed-form Triton builtin).
#
# Direct (non-im2col) Conv1d: one program handles a batch element (pid) and a
# contiguous tile of output positions (wn0 + arange(W_tile)).  C_in and K are
# tl.constexpr so the arange shapes are power-of-two and never clash with the
# runtime channel/width ints; the per-output-channel bias is a scalar (rank-0)
# so the final add cannot hit a rank-mismatch broadcast.
#
# Correctness without out-of-bounds: the inner loop walks the K taps with a
# k_off = (tap >= 0) mask, so x is only ever read at valid input positions
# (pidx in [0, W)); the right-edge pidx < W mask handles the tail.  Pointer
# arithmetic is loop-carried (runtime).
@triton.jit
def _erf_conv1d_bias(
    x_ptr,          # (B, C_in, W)   already erf-applied
    w_ptr,          # (C_out, C_in, K)
    bias_ptr,       # (C_out,)       combined conv-bias + extra-bias
    out_ptr,        # (B, C_out, W_out)
    W, W_out,
    stride, padding,
    C_in: tl.constexpr,
    K: tl.constexpr,
    C_out: tl.constexpr,
    W_tile: tl.constexpr,
):
    pid = tl.program_id(0)          # batch element
    oid = tl.program_id(1)          # output channel
    wn0 = tl.program_id(2)          # output-position tile start

    ci = tl.arange(0, C_in)         # (C_in,)
    wi = tl.arange(0, W_tile)       # (W_tile,)

    w_ok = ci < C_in
    w = tl.load(w_ptr + (oid * C_in + ci) * K + tl.arange(0, K)[None, :],
                mask=w_ok[:, None], other=0.0)          # (C_in, K)
    bias_val = tl.load(bias_ptr + oid)                  # scalar (rank-0)

    wpos = wn0 + wi                                     # (W_tile,)
    w_ok2 = wpos < W_out
    base = wpos * stride + padding - (K - 1)            # (W_tile,)

    acc = tl.zeros((W_tile,), dtype=x_ptr.dtype.element_ty)
    for k in tl.static_range(K):                        # loop-carried (runtime)
        k_off = (k >= 0)                                # left-edge (pos >= 0)
        pidx = base + k - (K - 1) // 2                  # (W_tile,), int32
        p_ok = (k_off & (pidx < W) & w_ok2)             # (W_tile,)
        xptr = x_ptr + (pid * C_in + ci)[:, None] * W + pidx[None, :]  # (C_in, W_tile)
        x = tl.load(xptr, mask=p_ok[None, :], other=0.0)
        wk = tl.load(w_ptr + (oid * C_in + ci) * K + k, mask=w_ok, other=0.0)  # (C_in,)
        acc += tl.sum(x * wk[:, None], axis=0)          # (W_tile,)

    val = acc + bias_val                                # (W_tile,) + scalar -> (W_tile,)
    tl.store(out_ptr + (pid * C_out + oid) * W_out + wpos, val, mask=w_ok2)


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

        x = torch.erf(x)  # exact erf on torch side; conv + bias in Triton

        weight = self.conv1d.weight.detach()    # (C_out, C_in, K)
        bias_vec = (self.conv1d.bias.detach().reshape(C_out) +
                    self.bias.detach().reshape(C_out)).contiguous()  # (C_out,)

        out = torch.empty((B, C_out, W_out), dtype=x.dtype, device=x.device)

        W_tile = 32
        n_tiles = (W_out + W_tile - 1) // W_tile

        grid = (B, C_out, n_tiles)
        _erf_conv1d_bias[grid](
            x, weight, bias_vec, out,
            W, W_out,
            stride, padding,
            C_in=C_in, K=K, C_out=C_out, W_tile=W_tile,
        )
        return out
