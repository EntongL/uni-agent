import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _deconv2d_fwd(
    x_ptr, w_ptr, b_ptr, y_ptr,
    n_b, n_ic, n_oc, in_h, in_w, out_h, out_w,
    k_h, k_w, st_h, st_w, pad_h, pad_w,
    BM: tl.constexpr, BN: tl.constexpr, C: tl.constexpr,
):
    # pid0 -> (batch, oc_block); pid1 -> h_out; pid2 -> w_out.
    pid0 = tl.program_id(0)
    h_out = tl.program_id(1)
    w_out = tl.program_id(2)

    n = pid0 // (n_oc // BM)
    oc_base = (pid0 % (n_oc // BM)) * BM

    w_off = w_out * BN + tl.arange(0, BN)
    w_valid = w_off < out_w
    oc = oc_base + tl.arange(0, BM)
    cidx = tl.arange(0, C)
    c_valid = cidx < n_ic

    y_base = y_ptr + (n * n_oc + oc)[:, None] * (out_h * out_w) + (h_out * out_w + w_off)[None, :]
    y_mask = w_valid[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    x_base = x_ptr + n * n_ic * in_h * in_w
    w_base = w_ptr + oc_base * n_ic

    for ky in range(k_h):
        for kx in range(k_w):
            ih = h_out * st_h + ky - pad_h
            iw = w_out * st_w + kx - pad_w
            in_bounds = (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
            # Input vector over channels: (C,), zeroed where channel/coord is out of range.
            xv = tl.load(x_base + cidx * (in_h * in_w) + ih * in_w + iw,
                         mask=c_valid & in_bounds, other=0.0)
            # Weight vector over channels for each oc: (BM, C).
            wv = tl.load(w_base + oc[:, None] * n_ic + cidx[None, :] + (ky * k_w + kx))
            # y[m, w] += sum_c wv[m, c] * xv[c]
            acc += tl.sum(wv * xv[None, :], axis=1)[:, None]

    bv = tl.load(b_ptr + oc)
    acc += bv[:, None]
    tl.store(y_base, acc, mask=y_mask)


@triton.jit
def _relu_pool2x2(
    y_ptr, o_ptr,
    n_b, n_c, in_h, in_w, out_h, out_w,
    BM: tl.constexpr,
):
    # pid0 -> (batch, oc_block); pid1 -> ph; pid2 -> pw.
    pid0 = tl.program_id(0)
    ph = tl.program_id(1)
    pw = tl.program_id(2)

    n = pid0 // (n_c // BM)
    oc_base = (pid0 % (n_c // BM)) * BM

    oc = oc_base + tl.arange(0, BM)
    cy = ph * 2 + tl.arange(0, 2)
    cx = pw * 2 + tl.arange(0, 2)

    ptrs = y_ptr + (n * n_c + oc)[:, None, None] * (in_h * in_w) \
        + (cy[None, :, None] * in_w + cx[None, None, :])
    m = (cy[None, :, None] < in_h) & (cx[None, None, :] < in_w)
    v = tl.load(ptrs, mask=m, other=0.0)
    v = tl.maximum(v, 0.0)
    mx = tl.max(tl.max(v, axis=1), axis=1)

    optr = o_ptr + (n * n_c + oc) * (out_h * out_w) + ph * out_w + pw
    tl.store(optr, mx)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding,
                 output_padding, bias):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding, bias=bias,
        )

    def forward(self, x):
        n_b, n_ic, in_h, in_w = x.shape
        n_oc = self.deconv.out_channels
        k_h = self.deconv.kernel_size[0]
        k_w = self.deconv.kernel_size[1]
        st_h = self.deconv.stride[0]
        st_w = self.deconv.stride[1]
        pad_h = self.deconv.padding[0]
        pad_w = self.deconv.padding[1]
        out_h = (in_h - 1) * st_h - 2 * pad_h + k_h + self.deconv.output_padding[0]
        out_w = (in_w - 1) * st_w - 2 * pad_w + k_w + self.deconv.output_padding[1]

        y = torch.empty((n_b, n_oc, out_h, out_w), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        C = max(16, triton.next_power_of_2(max(n_ic, 1)))
        _deconv2d_fwd[(n_b * (n_oc // BM), out_h, out_w)](
            x, self.deconv.weight, self.deconv.bias, y,
            n_b, n_ic, n_oc, in_h, in_w, out_h, out_w,
            k_h, k_w, st_h, st_w, pad_h, pad_w,
            BM=BM, BN=BN, C=C,
        )

        ph = out_h // 2
        pw = out_w // 2
        out = torch.empty((n_b, n_oc, ph, pw), device=x.device, dtype=x.dtype)
        _relu_pool2x2[(n_b * (n_oc // BM), ph, pw)](
            y, out, n_b, n_oc, out_h, out_w, ph, pw,
            BM=BM,
        )
        return out
