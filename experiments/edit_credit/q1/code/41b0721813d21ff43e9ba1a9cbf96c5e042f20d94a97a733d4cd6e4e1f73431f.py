import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# torch.erf(x) -> Conv1d -> +bias, with the Conv1d + bias kept in Triton.
# erf stays exact on the torch side (it has no closed-form Triton builtin).
#
# Direct (non-im2col) Conv1d: one program handles a batch element (pid) and a
# contiguous tile of output positions (wn0 + arange(W_tile)).  The whole
# (C_in, K, W_tile) gather is fully masked and pointer arithmetic is
# loop-carried (runtime).  K is passed as tl.constexpr so the weight vector is
# exactly (K,) and the reduction yields a clean rank-1 (W_tile,) accumulator.
# The combined bias is passed as a scalar (rank-0) to avoid any rank-mismatch
# broadcast at the final add.
@triton.jit
def _erf_conv1d_bias(
    x_ptr,          # (B, C_in, W)   already erf-applied
    w_ptr,          # (C_out, C_in, K)
    bias_ptr,       # (C_out, 1)     combined conv-bias + extra-bias
    out_ptr,        # (B, C_out, W_out)
    C_in, W, C_out, W_out,
    stride, padding,
    K: tl.constexpr,
    C_in_pow2: tl.constexpr,
    W_tile: tl.constexpr,
):
    pid = tl.program_id(0)          # batch element
    oid = tl.program_id(1)          # output channel
    wn0 = tl.program_id(2)          # output-position tile start

    ci = tl.arange(0, C_in_pow2)    # (C_in_pow2,)
    ki = tl.arange(0, K)            # (K,)
    wi = tl.arange(0, W_tile)       # (W_tile,)

    w_ok = ci < C_in
    w = tl.load(w_ptr + (oid * C_in + ci) * K + ki[None, :],
                mask=w_ok[:, None], other=0.0)          # (C_in_pow2, K)
    bias_val = tl.load(bias_ptr + oid)                  # scalar (rank-0)

    wpos = wn0 + wi                                     # (W_tile,)
    w_ok2 = wpos < W_out
    pos = wpos[None, None, :] * stride + padding - (K - 1)  # (1, 1, W_tile)
    pidx = (pos + ki[None, :, None] - (K - 1) // 2).to(tl.int32)  # (1, K, W_tile)

    p_ok = ((ci[:, None, None] < C_in) &
            (pidx >= 0) & (pidx < W) & w_ok2[None, None, :])     # (C_in_pow2, K, W_tile)

    # full x pointer formed inside the kernel -> runtime (loop-carried)
    xptr = x_ptr + ((pid * C_in + ci)[:, None, None] * W + pidx)  # (C_in_pow2, K, W_tile)
    x = tl.load(xptr, mask=p_ok, other=0.0)                    # (C_in_pow2, K, W_tile)

    wv = tl.reshape(w, (C_in_pow2, 1, K))                      # (C_in_pow2, 1, K)
    acc = tl.sum(x * wv, axis=2)                               # (C_in_pow2, W_tile)
    acc = tl.sum(acc, axis=0)                                  # (W_tile,)
    val = acc + bias_val                                       # (W_tile,) + scalar -> (W_tile,)

    tl.store(out_ptr + (pid * C_out + oid) * W_out + wpos, val, mask=w_ok2)


def _next_pow2(n):
    n = int(n)
    p = 1
    while p < n:
        p <<= 1
    return p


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
        C_in_pow2 = _next_pow2(C_in)

        grid = (B, C_out, n_tiles)
        _erf_conv1d_bias[grid](
            x, weight, bias_vec, out,
            C_in, W, C_out, W_out,
            stride, padding,
            K=K, C_in_pow2=C_in_pow2, W_tile=W_tile,
        )
        return out
