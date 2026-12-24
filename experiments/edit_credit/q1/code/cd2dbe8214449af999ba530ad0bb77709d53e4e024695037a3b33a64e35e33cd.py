import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_expm1_kernel(
    x_ptr, w_ptr, cb_ptr, bias_ptr, out_ptr,
    batch, in_ch, out_ch, length, ksize,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    l0 = tl.program_id(2) * BLOCK_L

    out_len = length - ksize + 1
    l_offs = l0 + tl.arange(0, BLOCK_L)
    l_mask = l_offs < out_len

    # X[l, ic, k] = x[b, ic, l + k]
    ic_offs = tl.arange(0, 8)
    k_offs = tl.arange(0, 8)
    xmask = (l_mask[:, None, None]
             & (ic_offs[None, :, None] < in_ch)
             & (k_offs[None, None, :] < ksize))
    xv = tl.load(
        x_ptr + b * in_ch * length
        + ic_offs[None, :, None] * length
        + (l_offs[:, None, None] + k_offs[None, None, :]),
        mask=xmask, other=0.0,
    )
    # W[ic, k] = w[oc, ic, k]
    wmask = (ic_offs[:, None] < in_ch) & (k_offs[None, :] < ksize)
    wv = tl.load(
        w_ptr + oc * in_ch * ksize
        + ic_offs[:, None] * ksize
        + k_offs[None, :],
        mask=wmask, other=0.0,
    )
    # conv[l] = sum_{ic,k} x[b,ic,l+k] * w[oc,ic,k]
    prod = xv * wv[None, :, :]
    acc = tl.sum(tl.sum(prod, axis=2), axis=1)
    cb = tl.load(cb_ptr + oc)
    bias = tl.load(bias_ptr + oc)
    v = acc + cb + bias
    # expm1(v): Taylor series for small |v| to avoid catastrophic
    # cancellation in exp(v)-1; exp(v)-1 otherwise. All float32.
    small = tl.abs(v) < 0.5
    series = v * (1.0 + v * (0.5 + v * (1.0 / 6.0 + v * (1.0 / 24.0
                + v * (1.0 / 120.0 + v * (1.0 / 720.0 + v * (1.0 / 5040.0)))))))
    big = tl.exp(v) - 1.0
    result = tl.where(small, series, big)
    tl.store(
        out_ptr + b * out_ch * out_len + oc * out_len + l_offs,
        result,
        mask=l_mask,
    )


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, in_ch, length = x.shape
        out_len = length - self.kernel_size + 1
        out = torch.empty((batch, self.out_channels, out_len),
                          device=x.device, dtype=torch.float32)
        BLOCK_L = 32
        grid = (batch, self.out_channels, (out_len + BLOCK_L - 1) // BLOCK_L)
        _conv1d_expm1_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch, in_ch, self.out_channels, length, self.kernel_size,
            BLOCK_L=BLOCK_L,
        )
        return out
