import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, weight_ptr, bias_ptr, convbias_ptr, out_ptr,
                        in_channels, out_channels, width, kernel_size,
                        BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    oc = tl.program_id(1)

    # weight shape: (out_channels, in_channels, kernel_size)
    # conv bias shape: (out_channels,)
    # bias (max) shape: (out_channels, 1)

    # load weight for this output channel: (in_channels, kernel_size)
    w = tl.load(weight_ptr + oc * in_channels * kernel_size
                + tl.arange(0, in_channels) * kernel_size
                + tl.arange(0, kernel_size)[None, :])

    cb = tl.load(convbias_ptr + oc)
    mb = tl.load(bias_ptr + oc)

    # x shape: (batch, in_channels, width)
    x_base = x_ptr + batch * in_channels * width

    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        # gather x for each kernel tap: result (in_channels, BLOCK_W)
        # out[n] = sum_ic sum_k w[ic,k] * x[ic, n-k]  (valid conv, padding=1)
        # For kernel_size=3: x[ic, n-1], x[ic, n], x[ic, n+1]
        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty) + cb
        for k in range(0, kernel_size):
            # index n - (kernel_size-1) + k  ... standard conv1d with padding
            # F.conv1d default padding = kernel_size//2 = 1
            # out[n] = sum_k w[k] * x_padded[n + k] where x_padded has 1 pad each side
            # x_padded[i] = x[i-1] for i in [1, width]
            # so x_padded[n+k] = x[n+k-1]
            idx = cols + k - 1
            xmask = mask & (idx >= 0) & (idx < width)
            xv = tl.load(x_base + tl.arange(0, in_channels) * width + idx[None, :],
                         mask=xmask[None, :], other=0.0)
            acc += tl.sum(w * xv, axis=0)
        res = tl.maximum(acc, mb)
        tl.store(out_ptr + batch * out_channels * width + oc * width + cols,
                 res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        grid = (x.shape[0], self._out_channels)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.bias, self.conv.bias, out,
            self._in_channels, self._out_channels, x.shape[2],
            self._kernel_size,
            BLOCK_W=64,
        )
        return out
