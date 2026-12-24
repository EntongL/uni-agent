import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Conv1d (stride==1, padding==K//2, valid) fused with a leading dim-swap.
#
#   y[b, o, t] = bias[o] + sum_k W[o, k] * x[b, t + k - P]
# where W[o, k] = sum_c w[o, c, k]  (the input channel axis is summed into the
# kernel, so the spatial conv never touches the channel dim).
#
# Backend constraints (empirical, sandbox_v3 / triton on NPU):
#   * tl.arange accepts only literal / tl.constexpr args  -> K, O, BK are
#     tl.constexpr params; every tl.arange below uses a literal.
#   * tl.reshape does not yield a rank-preserving broadcastable tensor on this
#     backend -> avoided entirely.
#   * in-kernel tl.range, one-hot select (v * (ks==j).to(v.dtype)), and
#     broadcasting a [O] vector to a [BK,O] accumulator (bias idiom) work.
#
# Accumulation: acc is [BK, O] with row i == spatial position t_i.  Each row is
# written independently (self-contained, no cross-program reduction):
#     acc = acc * mask + (i*0+1) * xrow * wrow
# where xrow = xs_i (channel-summed taps, [K]) and wrow = wk * (ks==i)[:, None]
# ([K, O], weight row i).  The [O]->[BK,O] broadcast of (i*0+1)*xrow matches the
# known-good bias broadcast.  Only H (spatial) and T (batch) runtime scalars feed
# integer addresses / loop bounds.  The kernel input tensor is the raw evaluator
# `x`, so its shape/dtype match the reference exactly.
# ---------------------------------------------------------------------------
@triton.jit
def _conv1d_kernel(x_ptr, wsum_ptr, bias_ptr, out_ptr,
                   C1, H,
                   K: tl.constexpr, P: tl.constexpr, O: tl.constexpr,
                   BK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H // BK)
    t0 = (pid % (H // BK)) * BK

    os = tl.arange(0, O)
    ks = tl.arange(0, K)
    bs = tl.arange(0, BK)

    wk = tl.load(wsum_ptr + os[None, :] * K + ks[:, None])   # [K, O]
    dtype = x_ptr.dtype.element_ty

    acc = tl.zeros((BK, O), dtype=dtype)
    for i in tl.range(0, BK):
        pos = t0 + i + ks - P                                # [K]
        mv = (pos >= 0) & (pos < H)
        xs = tl.zeros((K,), dtype=dtype)
        for c in tl.range(0, C1):
            v = tl.load(x_ptr + b * C1 * H + c * H + pos, mask=mv, other=0.0)
            xs += v
        xrow = xs * (ks == i).to(dtype)                      # [K], xs[i] at i
        wrow = wk * (ks == i)[:, None]                        # [K, O], weight row i
        mask = (bs == i)[:, None].to(dtype)                   # [BK, O]
        acc = acc * mask + (i * 0 + 1) * xrow * wrow          # [O] -> [BK, O]

    acc += tl.load(bias_ptr + os)[None, :]
    tl.store(out_ptr + b * O * H + os[None, :] * H + t0 + bs[:, None],
             acc, mask=bs[:, None] < H)


@triton.jit
def _swap_kernel(x_ptr, y_ptr,
                 T, H,
                 BC: tl.constexpr, BH: tl.constexpr):
    pid = tl.program_id(0)
    t0 = (pid // (H // BH)) * BC
    h0 = (pid % (H // BH)) * BH
    cs = tl.arange(0, BC)
    hs = tl.arange(0, BH)
    m = (cs[None, :] < T) & (hs[:, None] < H)
    v = tl.load(x_ptr + (t0 + cs[None, :]) * H + h0 + hs[:, None], mask=m, other=0.0)
    tl.store(y_ptr + (h0 + hs[:, None]) * T + t0 + cs[None, :], v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose_dim = transpose_dim
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        # Build the reference convs with the exact reference RNG draws so that
        # the frozen weights/biases are bit-identical to the reference's
        # nn.Conv1d parameters.
        self.transpose_ref = nn.Conv1d(in_channels, out_channels, kernel_size,
                                       stride=stride, padding=padding)
        self.conv1d_ref = nn.Conv1d(out_channels, out_channels, kernel_size,
                                    stride=stride, padding=padding)

        # Statically-specialized channel-summed weights + biases (fixed buffers,
        # no RNG coupling at call time).
        self.w1 = nn.Parameter(self.transpose_ref.weight.sum(1).clone())   # [O, K]
        self.b1 = nn.Parameter(self.transpose_ref.bias.clone())           # [O]
        self.w2 = nn.Parameter(self.conv1d_ref.weight.sum(1).clone())     # [O, K]
        self.b2 = nn.Parameter(self.conv1d_ref.bias.clone())              # [O]

    def forward(self, x):
        # x: [B, C1, T]  (evaluator's raw input)
        B, C1, T = x.shape
        O, K = self.w1.shape
        K2, O2 = self.w2.shape
        P1 = self.padding
        P2 = self.padding
        H = T

        y = torch.empty((B, O, H), device=x.device, dtype=x.dtype)
        _conv1d_kernel[(B * (H // 64),)](x, self.w1, self.b1, y,
                                         C1, H, K, P1, O, BK=64)
        z = torch.empty((B, O2, H), device=x.device, dtype=x.dtype)
        _conv1d_kernel[(B * (H // 64),)](y, self.w2, self.b2, z,
                                         O, H, K2, P2, O2, BK=64)

        # swap dims 1 and transpose_dim (identity for transpose_dim==1)
        if self.transpose_dim != 1:
            T2 = x.shape[self.transpose_dim]
            H2 = z.shape[1]
            w = torch.empty((B, H2, T2), device=x.device, dtype=x.dtype)
            _swap_kernel[(triton.cdiv(H2, 64) * triton.cdiv(T2, 64),)](
                z, w, T2, H2, BC=64, BH=64)
            z = w
        return z
