import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cbias_ptr, bias_ptr, out_ptr,
                        batch_size, in_channels, out_channels, width,
                        kernel_size,
                        BLOCK_W: tl.constexpr, BLOCK_O: tl.constexpr):
    b = tl.program_id(0)
    oc_block = tl.program_id(1)

    oc_off = oc_block * BLOCK_O + tl.arange(0, BLOCK_O)
    oc_mask = oc_off < out_channels

    # w shape: (out_channels, in_channels, kernel_size)
    # conv bias shape: (out_channels,)
    # element bias shape: (out_channels, 1)
    w = tl.load(w_ptr + (oc_off * in_channels + tl.arange(0, in_channels) * kernel_size
                         + tl.arange(0, kernel_size)[None, :]),
                mask=oc_mask[:, None, None], other=0.0)
    cbias = tl.load(cbias_ptr + oc_off, mask=oc_mask, other=0.0)
    ebias = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)

    # x shape: (batch, in_channels, width)
    # For each output position p in [0, width), sum over ic, k:
    #   x[b, ic, p + k] * w[oc, ic, k]   (kernel_size=3, padding=1, so p+k in [0, width))
    # Actually with padding=1 and kernel_size=3, output width = width
    # out[p] = sum_ic sum_k x[b, ic, p + k - 1] * w[oc, ic, k]  for k in 0..2
    # i.e. x index = p + k - 1, range [p-1, p+1]

    for w_start in range(0, width, BLOCK_W):
        w_off = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_off < width

        # load x[b, :, w_off] -> (in_channels, BLOCK_W)
        x_tile = tl.load(x_ptr + (b * in_channels + tl.arange(0, in_channels)) * width
                         + w_off[None, :],
                         mask=w_mask[None, :], other=0.0)

        # For each output position p = w_off, we need x at p-1, p, p+1
        # out[p] = sum_ic ( x[ic, p-1]*w[oc,ic,0] + x[ic, p]*w[oc,ic,1] + x[ic, p+1]*w[oc,ic,2] )
        # x[ic, p-1] = x_tile shifted right by 1
        # We can compute this via: for each k in 0..kernel_size-1, x index = p + k - 1

        # Compute contribution: sum over ic and k
        # result[oc, p] = sum_ic sum_k x[b, ic, p+k-1] * w[oc, ic, k]
        # = sum_k sum_ic x[b, ic, p+k-1] * w[oc, ic, k]

        # For k=0: x index = p-1
        # For k=1: x index = p
        # For k=2: x index = p+1

        # x_tile[ic, j] = x[b, ic, w_start + j]
        # For output p = w_start + j:
        #   k=0: x[b, ic, w_start + j - 1] = x_tile[ic, j-1]
        #   k=1: x[b, ic, w_start + j]     = x_tile[ic, j]
        #   k=2: x[b, ic, w_start + j + 1] = x_tile[ic, j+1]

        # We need to handle boundary: j=0 -> j-1 = -1 (padding), j=BLOCK_W-1 -> j+1 = BLOCK_W (out of tile)
        # For padding: x index < 0 or >= width -> 0

        # Compute for each k
        # k=0: x_idx = w_off - 1, valid if w_off - 1 >= 0
        x_k0 = tl.load(x_ptr + (b * in_channels + tl.arange(0, in_channels)) * width
                       + (w_off - 1)[None, :],
                       mask=(w_off - 1 >= 0)[None, :] & (w_off - 1 < width)[None, :], other=0.0)
        # k=1: x_idx = w_off
        x_k1 = x_tile
        # k=2: x_idx = w_off + 1, valid if w_off + 1 < width
        x_k2 = tl.load(x_ptr + (b * in_channels + tl.arange(0, in_channels)) * width
                       + (w_off + 1)[None, :],
                       mask=(w_off + 1 < width)[None, :], other=0.0)

        # w[oc, ic, k] for k=0,1,2
        w_k0 = tl.load(w_ptr + oc_off * in_channels * kernel_size
                       + tl.arange(0, in_channels) * kernel_size + 0,
                       mask=oc_mask[:, None], other=0.0)  # (BLOCK_O, in_channels)
        w_k1 = tl.load(w_ptr + oc_off * in_channels * kernel_size
                       + tl.arange(0, in_channels) * kernel_size + 1,
                       mask=oc_mask[:, None], other=0.0)
        w_k2 = tl.load(w_ptr + oc_off * in_channels * kernel_size
                       + tl.arange(0, in_channels) * kernel_size + 2,
                       mask=oc_mask[:, None], other=0.0)

        # out[oc, p] = sum_ic (x_k0[ic,p]*w_k0[oc,ic] + x_k1[ic,p]*w_k1[oc,ic] + x_k2[ic,p]*w_k2[oc,ic])
        # x_k? shape: (in_channels, BLOCK_W), w_k? shape: (BLOCK_O, in_channels)
        # result: (BLOCK_O, BLOCK_W)
        result = (tl.sum(x_k0[None, :, :] * w_k0[:, :, None], axis=1)
                  + tl.sum(x_k1[None, :, :] * w_k1[:, :, None], axis=1)
                  + tl.sum(x_k2[None, :, :] * w_k2[:, :, None], axis=1))
        # result shape: (BLOCK_O, BLOCK_W)

        result = result + cbias[:, None]
        result = tl.maximum(result, ebias[:, None])

        tl.store(out_ptr + (b * out_channels + oc_off) * width + w_off[None, :],
                 result,
                 mask=oc_mask[:, None] & w_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_channels, x.shape[2]),
                          device=x.device, dtype=x.dtype)
        batch_size = x.shape[0]
        width = x.shape[2]
        BLOCK_W = 64
        BLOCK_O = 16
        grid = (batch_size, tl.cdiv(self.out_channels, BLOCK_O))
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            batch_size, self.in_channels, self.out_channels, width,
            self.kernel_size,
            BLOCK_W=BLOCK_W, BLOCK_O=BLOCK_O,
        )
        return out
