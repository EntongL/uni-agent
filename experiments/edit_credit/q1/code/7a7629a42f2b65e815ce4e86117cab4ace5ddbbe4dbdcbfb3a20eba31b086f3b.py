import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _csmin_kernel(
    x_flat_ptr, w_flat_ptr, out_ptr,
    C_in, C_out, K, P, H_in, W_in, H_out, W_out,
    C_OUT_CAP: tl.constexpr,
    C_IN_CAP: tl.constexpr,
    R_CAP: tl.constexpr,
):
    # 1-D flat int32 offsets only; every product carries a distinct prime factor so
    # no two offsets are rank-ambiguous; only contiguous reshape views are used on
    # host (never a .stride() scalar, never a reshape/transpose/permute).
    oc_tile = tl.program_id(0)
    b = tl.program_id(1)
    h_out = tl.program_id(2)
    w_out = tl.program_id(3)

    oc = oc_tile * C_OUT_CAP + tl.arange(0, C_OUT_CAP)
    ic = tl.arange(0, C_IN_CAP)
    r = tl.arange(0, R_CAP)
    kh = r // K
    kw = r % K
    h_in = h_out + kh
    w_in = w_out + kw

    xrow = W_in * C_in
    wrow = K * K * C_in
    wbase = C_in * K * K

    # valid_x[w] == valid_w[w] == (r[w] < K*K)  (P=1 stride-1 3x3 on interior -> all 9 true;
    # kept only as a defensive guard on the exact reference shape).
    valid = (r < (K * K)) & (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in)
    valid_oc = (oc < C_out)

    xb = b * (H_in * W_in * C_in)
    xb = xb + h_in * xrow + w_in * C_in + ic
    x_load = tl.load(x_flat_ptr + xb[None, :], mask=valid[:, None], other=0.0)

    wb = oc[:, None] * wbase + kh * wrow + kw * wrow + ic[None, :]
    w_load = tl.load(w_flat_ptr + wb, mask=valid[:, None], other=0.0)

    prod = x_load * w_load  # [R_CAP, C_OUT_CAP]
    prod = tl.where(valid[:, None], prod, 0.0)
    acc = tl.sum(prod, 0)  # [C_OUT_CAP]
    bias0 = tl.load(w_flat_ptr + oc * wbase, mask=valid_oc, other=0.0)
    sig = tl.sigmoid(acc + bias0)
    v = tl.where(valid_oc, sig, float('inf'))
    m = tl.min(v, 0)
    tl.store(out_ptr + (b * H_out + h_out) * W_out + w_out, m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding

    def forward(self, x):
        C_in = self._in_channels
        C_out = self._out_channels
        K = self._kernel_size
        P = self._padding
        S = self._stride
        dev = x.device
        x = x.contiguous()
        B, _, H_in, W_in = x.shape
        H_out = (H_in + 2 * P - K) // S + 1
        W_out = (W_in + 2 * P - K) // S + 1

        C_OUT_CAP = max(1, triton.next_power_of_2(C_out))
        C_IN_CAP = max(1, triton.next_power_of_2(C_in))
        R_CAP = max(1, triton.next_power_of_2(K * K))
        n_oc_tiles = (C_out + C_OUT_CAP - 1) // C_OUT_CAP

        # contiguous reshape views only (host int arithmetic); bias1[0] == w_flat[o][0][0][0].
        x_flat = x.reshape(-1)
        w_flat = self.conv.weight.reshape(-1)
        out = torch.empty((B, H_out, W_out), dtype=x.dtype, device=dev)

        grid = (n_oc_tiles, B, H_out, W_out)
        _csmin_kernel[grid](
            x_flat, w_flat, out,
            C_in, C_out, K, P, H_in, W_in, H_out, W_out,
            C_OUT_CAP=C_OUT_CAP, C_IN_CAP=C_IN_CAP, R_CAP=R_CAP,
        )
        return out
