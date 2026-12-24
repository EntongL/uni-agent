import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_max_kernel(x_ptr, w_ptr, cbias_ptr, bias_ptr, out_ptr,
                        batch_size, out_channels, width,
                        IN_CHANNELS: tl.constexpr, KERNEL_SIZE: tl.constexpr,
                        BLOCK_W: tl.constexpr, BLOCK_O: tl.constexpr):
    b = tl.program_id(0)
    oc_block = tl.program_id(1)

    oc_off = oc_block * BLOCK_O + tl.arange(0, BLOCK_O)
    oc_mask = oc_off < out_channels

    cbias = tl.load(cbias_ptr + oc_off, mask=oc_mask, other=0.0)
    ebias = tl.load(bias_ptr + oc_off, mask=oc_mask, other=0.0)

    # w[oc, ic, k]: weight pointer index = oc * IN_CHANNELS * KERNEL_SIZE + ic * KERNEL_SIZE + k
    # We need shape (BLOCK_O, IN_CHANNELS) for each k
    # oc_off[:, None] has shape (BLOCK_O, 1), tl.arange(0, IN_CHANNELS)[None, :] has shape (1, IN_CHANNELS)
    ic_off = tl.arange(0, IN_CHANNELS)
    # w index for k=0: oc * IC * KS + ic * KS + 0
    w_idx = oc_off[:, None] * IN_CHANNELS * KERNEL_SIZE + ic_off[None, :] * KERNEL_SIZE
    w_k0 = tl.load(w_ptr + w_idx + 0, mask=oc_mask[:, None], other=0.0)
    w_k1 = tl.load(w_ptr + w_idx + 1, mask=oc_mask[:, None], other=0.0)
    w_k2 = tl.load(w_ptr + w_idx + 2, mask=oc_mask[:, None], other=0.0)

    for w_start in range(0, width, BLOCK_W):
        w_off = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_off < width

        # x index: (b * IN_CHANNELS + ic) * width + pos
        # shape (IN_CHANNELS, BLOCK_W)
        x_base = (b * IN_CHANNELS + ic_off) * width
        # x_k0: x[b, ic, w_off - 1]
        x_k0 = tl.load(x_ptr + x_base[:, None] + (w_off - 1)[None, :],
                       mask=((w_off - 1) >= 0)[None, :] & ((w_off - 1) < width)[None, :],
                       other=0.0)
        # x_k1: x[b, ic, w_off]
        x_k1 = tl.load(x_ptr + x_base[:, None] + w_off[None, :],
                       mask=w_mask[None, :], other=0.0)
        # x_k2: x[b, ic, w_off + 1]
        x_k2 = tl.load(x_ptr + x_base[:, None] + (w_off + 1)[None, :],
                       mask=((w_off + 1) < width)[None, :], other=0.0)

        # result[oc, p] = sum_ic (x_k0[ic,p]*w_k0[oc,ic] + x_k1[ic,p]*w_k1[oc,ic] + x_k2[ic,p]*w_k2[oc,ic])
        # x_k?: (IN_CHANNELS, BLOCK_W), w_k?: (BLOCK_O, IN_CHANNELS)
        # x_k0[None,:,:] * w_k0[:,:,None] -> (BLOCK_O, IN_CHANNELS, BLOCK_W)
        # sum over axis=1 -> (BLOCK_O, BLOCK_W)
        result = (tl.sum(x_k0[None, :, :] * w_k0[:, :, None], axis=1)
                  + tl.sum(x_k1[None, :, :] * w_k1[:, :, None], axis=1)
                  + tl.sum(x_k2[None, :, :] * w_k2[:, :, None], axis=1))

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
        grid = (batch_size, (self.out_channels + BLOCK_O - 1) // BLOCK_O)
        _conv1d_max_kernel[grid](
            x, self.conv.weight, self.conv.bias, self.bias, out,
            batch_size, self.out_channels, width,
            IN_CHANNELS=self.in_channels, KERNEL_SIZE=self.kernel_size,
            BLOCK_W=BLOCK_W, BLOCK_O=BLOCK_O,
        )
        return out
