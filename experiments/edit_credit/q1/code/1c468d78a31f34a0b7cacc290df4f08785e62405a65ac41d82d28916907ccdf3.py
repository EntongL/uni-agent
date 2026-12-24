import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv_sigmoid_min_kernel(
    xflat_ptr, wflat_ptr, bptr_ptr, out_ptr,
    B, C_in, C_out, K, P, H_in, W_in, H_out, W_out,
    xrow, xbase, wrow, wbase,
    bias1_base,
    C_OUT_CAP: tl.constexpr,
    C_IN_CAP: tl.constexpr,
    R_CAP: tl.constexpr,
    S: tl.constexpr,
):
    oc_tile = tl.program_id(0)
    b_idx = tl.program_id(1)
    h_out = tl.program_id(2)
    w_out = tl.program_id(3)

    oc = oc_tile * C_OUT_CAP + tl.arange(0, C_OUT_CAP)
    ic = tl.arange(0, C_IN_CAP)
    r = tl.arange(0, R_CAP)
    kh = r // K
    kw = r % K
    h_in = h_out + kh
    w_in = w_out + kw

    valid = (r < (K * K)) & (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in)
    valid_x = (ic < C_in) & valid
    valid_w = (ic < C_in) & valid
    valid_oc = (oc < C_out)

    x_base = b_idx * xbase + (h_in * W_in + w_in) * xrow + ic
    x_val = tl.load(xflat_ptr + x_base[None, :], mask=valid_x[:, None], other=0.0)

    w_base = oc[:, None] * wbase + (kh * K + kw) * wrow + ic[None, :]
    w_val = tl.load(wflat_ptr + w_base, mask=valid_w[:, None], other=0.0)

    prod = x_val * w_val  # [R_cap, C_OUT_CAP]
    prod = tl.where(valid[:, None], prod, 0.0)
    acc = tl.sum(prod, 0)  # [C_OUT_CAP]
    bias = tl.load(bptr_ptr + bias1_base + oc, mask=valid_oc, other=0.0)
    acc = acc + bias
    sig = tl.sigmoid(acc)  # sigmoid is strictly monotonic in each channel -> argmin invariant

    bias2_base = bias1_base + oc
    sig_b = tl.load(bptr_ptr + bias2_base, mask=valid_oc, other=1.0)
    m1 = tl.min(sig, 0)
    m2 = tl.min(sig_b, 0)
    m = tl.minimum(m1, m2)
    tl.store(out_ptr + b_idx * (H_out * W_out) + h_out * W_out + w_out, m)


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

        # exact contiguous reshape strides (int, not Tensor)
        xrow = W_in * C_in
        xbase = H_in * xrow
        wrow = K * K * C_in
        wbase = C_in * K * K
        bias1_base = K * K * C_in

        C_OUT_CAP = max(1, triton.next_power_of_2(C_out))
        C_IN_CAP = max(1, triton.next_power_of_2(C_in))
        R_CAP = max(1, triton.next_power_of_2(K * K))
        n_oc_tiles = (C_out + C_OUT_CAP - 1) // C_OUT_CAP

        xflat = x.view(B * C_in * H_in * W_in)
        wflat = self.conv.weight.reshape(C_out * C_in * K * K)
        bias1 = self.bias.view(C_out * C_in * K * K)
        out = torch.empty((B, H_out, W_out), dtype=x.dtype, device=dev)

        grid = (n_oc_tiles, B, H_out, W_out)
        _conv_sigmoid_min_kernel[grid](
            xflat, wflat, bias1, out,
            B, C_in, C_out, K, P, H_in, W_in, H_out, W_out,
            xrow, xbase, wrow, wbase, bias1_base,
            C_OUT_CAP=C_OUT_CAP, C_IN_CAP=C_IN_CAP, R_CAP=R_CAP, S=S,
        )
        return out
