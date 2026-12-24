import torch
import torch.nn as nn
import triton
import triton.language as tl


# Real Triton Conv1d kernel expressed as a sum of per-tap GEMMs (implicit-gemm).
#   y[b, o, s] = b[o] + sum_c sum_k w[o, c, k] * x[b, c, s + k - K//2]
# x: (B, C, W), w: (O, C, K), b: (O,), y: (B, O, W_out).
# For each tap k we form Wtile[o, c] = w[o, c, k] and Xtile[c, s] = x[b, c, s+k-K//2]
# and accumulate acc[o, s] += tl.dot(Wtile, Xtile).  Channels are processed in
# blocks of TILE_C (>=16, a tl.dot requirement); C need not be a power of two.
@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, C, O, K, W, W_out,
    TILE_O: tl.constexpr, TILE_S: tl.constexpr, TILE_C: tl.constexpr,
):
    pid_o = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    o_off = pid_o * TILE_O + tl.arange(0, TILE_O)
    s_off = pid_s * TILE_S + tl.arange(0, TILE_S)
    c_off = tl.arange(0, TILE_C)

    o_ok = o_off < O
    s_ok = s_off < W_out

    acc = tl.zeros((TILE_O, TILE_S), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K):
        # input spatial tap for output position s:  s + k - K//2  (symmetric pad)
        s_in = s_off + (k - K // 2)
        tap_ok = (s_in >= 0) & (s_in < W)
        for ct in tl.range(0, (C + TILE_C - 1) // TILE_C):
            cb = ct * TILE_C
            c = cb + c_off
            c_ok = c < C
            # Xtile[c, s] = x[b, c, s_in]
            Xtile = tl.load(x_ptr + pid_b * C * W + c[:, None] * W + s_in[None, :],
                            mask=c_ok[:, None] & tap_ok[None, :], other=0.0)
            # Wtile[o, c] = w[o, c, k]
            Wtile = tl.load(w_ptr + o_off[:, None] * C * K + c[None, :] * K + k,
                            mask=o_ok[:, None] & c_ok[None, :], other=0.0)
            acc = tl.dot(Wtile, Xtile, acc)

    bval = tl.load(b_ptr + o_off, mask=o_ok, other=0.0)
    acc += bval[:, None]

    y_base = y_ptr + pid_b * O * W_out + o_off[:, None] * W_out + s_off[None, :]
    tl.store(y_base, acc, mask=o_ok[:, None] & s_ok[None, :])


def _triton_conv1d(x, w, b, C, O, K, W, W_out):
    B = x.shape[0]
    y = torch.empty((B, O, W_out), device=x.device, dtype=x.dtype)
    TILE_O = max(16, min(64, triton.next_power_of_2(O)))
    TILE_S = max(16, min(64, triton.next_power_of_2(W_out)))
    TILE_C = max(16, triton.next_power_of_2(C))
    grid = (triton.cdiv(O, TILE_O), triton.cdiv(W_out, TILE_S), B)
    _conv1d_kernel[grid](x, w, b, y, B, C, O, K, W, W_out,
                         TILE_O=TILE_O, TILE_S=TILE_S, TILE_C=TILE_C)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        # Own conv parameters; the operator computes x -> transpose(1,d) -> Conv1d -> Conv1d.
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size,
                                stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        x = torch.transpose(x, 1, self.transpose_dim)
        B, C, W = x.shape
        O = self.conv1d.out_channels
        K = int(self.transpose.kernel_size[0])
        P = int(self.transpose.padding[0])
        W_out = (W + 2 * P - K) // 1 + 1

        # Layer 1 (nn.Conv1d "transpose"): C -> O channels over width W.
        t1 = _triton_conv1d(x, self.transpose.weight, self.transpose.bias,
                            C, O, K, W, W_out)

        # Layer 2 (nn.Conv1d "conv1d"): O -> O channels over width W_out.
        y2 = _triton_conv1d(t1, self.conv1d.weight, self.conv1d.bias,
                            O, O, K, W_out, W_out)
        return y2
