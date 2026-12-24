import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_softplus_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_ch, out_ch, H, W,
    ksize, stride, padding, dilation,
    OUT_H, OUT_W,
    M_PER: tl.constexpr, N_PER: tl.constexpr, K_BLOCK: tl.constexpr,
):
    # Each program computes a (M_PER x N_PER) block of output pixels.
    #
    # The NPU golden is a full-precision (fp32) Conv2d whose result is
    # downcast to fp16 for comparison.  To match that fp16 rounding we need an
    # fp32 conv as close as possible to cudnn's, so we compute it with tl.dot
    # (tensor-core GEMM, the same primitive cudnn conv uses) instead of a scalar
    # accumulation loop.  The im2col gather is done with masked loads.
    m0 = tl.program_id(0) * M_PER
    n0 = tl.program_id(1) * N_PER

    m_off = m0 + tl.arange(0, M_PER)
    n_off = n0 + tl.arange(0, N_PER)

    K = in_ch * ksize * ksize
    k_off = tl.arange(0, K_BLOCK)
    k_valid = k_off < K
    ic = k_off // (ksize * ksize)
    r = k_off % (ksize * ksize)
    kh = r // ksize
    kw = r % ksize

    # xh depends on n_off, xw on m_off
    xh = n_off[None, :] * stride - padding + kh[:, None] * dilation
    xw = m_off[None, :] * stride - padding + kw[:, None] * dilation
    valid = (xh >= 0) & (xh < H) & (xw >= 0) & (xw < W) & k_valid[:, None]

    # gather x: [K_BLOCK, M]  (batch n fixed at n0 for this program)
    x_base = n0 * in_ch * H * W + ic[:, None] * H * W + xh * W + xw
    patch = tl.load(x_ptr + x_base, mask=valid, other=0.0).to(tl.float32)  # [K_BLOCK, M]

    # weight matrix [K_BLOCK, N]: row k=(ic,kh,kw), col oc
    oc_off = tl.arange(0, N_PER)
    w_row = k_off[:, None] * N_PER + oc_off[None, :]
    w_valid = k_valid[:, None] & (oc_off[None, :] < out_ch)
    wmat = tl.load(w_ptr + w_row, mask=w_valid, other=0.0).to(tl.float32)  # [K_BLOCK, N]

    # GEMM: out_block[M, N] = patch^T @ wmat
    acc = tl.dot(tl.trans(patch), wmat)  # [M, N] fp32

    # bias + softplus (fp32)
    bias = tl.load(b_ptr + oc_off, mask=oc_off < out_ch, other=0.0).to(tl.float32)
    acc = acc + bias[None, :]
    acc = tl.log(1.0 + tl.exp(acc))  # fp32

    # store as fp16 (matches the golden dtype)
    out_row = (n0 + n_off) * OUT_W + (m0 + m_off)
    out_off = out_row[None, :] + oc_off[None, :] * OUT_H * OUT_W
    store_mask = (oc_off[None, :] < out_ch)
    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty), mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
        )

    def forward(self, x):
        weight = self.conv2d.weight  # [out_ch, in_ch, k, k]
        bias = self.conv2d.bias      # [out_ch]

        n, c, H, W = x.shape
        out_ch = weight.shape[0]
        ksize = weight.shape[2]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]

        OUT_H = (H + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1
        OUT_W = (W + 2 * padding - dilation * (ksize - 1) - 1) // stride + 1

        out = torch.empty((n, out_ch, OUT_H, OUT_W), dtype=x.dtype, device=x.device)

        M_PER = 32
        N_PER = 32
        K = c * ksize * ksize
        K_BLOCK = 1
        while K_BLOCK < K:
            K_BLOCK *= 2

        grid = (n * (OUT_W // M_PER), OUT_H // N_PER)

        _conv2d_softplus_kernel[grid](
            x, weight, bias, out,
            n, c, out_ch, H, W,
            ksize, stride, padding, dilation,
            OUT_H, OUT_W,
            M_PER, N_PER, K_BLOCK,
        )
        return out
