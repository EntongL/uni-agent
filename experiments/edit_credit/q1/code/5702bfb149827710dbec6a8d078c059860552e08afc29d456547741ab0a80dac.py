import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_channels, out_channels, width, ksize,
    BLOCK_W: tl.constexpr,
):
    # Conv1d (stride=1, padding=0, dilation=1) expressed as a GEMM.
    # out_width = width - ksize + 1
    # For output position w: sum_ic sum_k x[bn, ic, w+k] * w[oc, ic, k]
    # = (x_tile[bn, w, :] (k x ic)) @ (w_tile[oc, :, k] (ic x k))
    pid = tl.program_id(0)
    oc = pid % out_channels
    bn = pid // out_channels

    out_width = width - ksize + 1
    w_idx = tl.arange(0, BLOCK_W)
    w_mask = w_idx < out_width

    acc = tl.zeros((BLOCK_W, 1), dtype=tl.float32)
    for k in range(ksize):
        p = w_idx + k
        p_mask = w_mask & (p < width)
        x_tile = tl.load(x_ptr + (bn * in_channels) * width + p[:, None]
                         + tl.arange(0, in_channels)[None, :],
                         mask=p_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + oc * in_channels * ksize
                         + tl.arange(0, in_channels) * ksize + k)
        w_tile = tl.reshape(w_tile, (in_channels, 1))
        acc += tl.dot(x_tile, w_tile)

    acc += tl.load(b_ptr + oc)
    tl.store(out_ptr + (bn * out_channels + oc) * out_width + w_idx,
             tl.reshape(acc, (BLOCK_W,)).to(out_ptr.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        out_width = W - K + 1
        out = torch.empty((B, C_out, out_width), device=x.device, dtype=x.dtype)
        weight = self.conv.weight
        bias = self.conv.bias
        BLOCK_W = 256
        grid = (B * C_out,)
        _conv1d_kernel[grid](
            x, weight, bias, out,
            C_in, C_out, W, K,
            BLOCK_W=BLOCK_W,
        )
        # add the module's extra bias (bias_shape broadcast over width)
        return out + self.bias
