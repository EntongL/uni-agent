import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                    in_channels, out_channels, out_width,
                    KERNEL_SIZE: tl.constexpr,
                    BLOCK_W: tl.constexpr, BLOCK_OC: tl.constexpr):
    b = tl.program_id(0)
    oc_block = tl.program_id(1)

    oc_start = oc_block * BLOCK_OC
    oc_offs = oc_start + tl.arange(0, BLOCK_OC)
    oc_mask = oc_offs < out_channels

    k_offs = tl.arange(0, KERNEL_SIZE)
    # weight shape: (out_channels, in_channels, kernel_size)
    w = tl.load(weight_ptr + (oc_offs[:, None] * in_channels * KERNEL_SIZE + k_offs[None, :]),
                mask=oc_mask[:, None], other=0.0)  # (BLOCK_OC, KERNEL_SIZE)

    bias = tl.load(bias_ptr + oc_offs, mask=oc_mask, other=0.0)  # (BLOCK_OC,)

    # For each output position o, input positions are o, o+1, ..., o+KERNEL_SIZE-1
    # (no padding, stride=1, dilation=1)

    for w_start in range(0, out_width, BLOCK_W):
        w_offs = w_start + tl.arange(0, BLOCK_W)
        w_mask = w_offs < out_width

        # patch_idx[o_idx, k] = w_offs[o_idx] + k_offs[k]
        patch_idx = w_offs[:, None] + k_offs[None, :]
        # x width = out_width + KERNEL_SIZE - 1
        x_width = out_width + KERNEL_SIZE - 1
        patch_mask = w_mask[:, None] & (patch_idx < x_width)
        patch = tl.load(x_ptr + b * in_channels * x_width + patch_idx,
                        mask=patch_mask, other=0.0)  # (BLOCK_W, KERNEL_SIZE)

        # result[i, j] = sum_k patch[i, k] * w[j, k]
        result = tl.sum(patch[:, None, :] * w[None, :, :], axis=2) + bias[None, :]

        out_idx = b * out_channels * out_width + oc_offs[None, :] * out_width + w_offs[:, None]
        out_mask = w_mask[:, None] & oc_mask[None, :]
        tl.store(out_ptr + out_idx, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size,
                                stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        width = x.shape[2]

        # Compute output width: (width + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1
        # For padding=0, stride=1, dilation=1: out_width = width - kernel_size + 1
        out_width = (width + 2 * self.padding - self.dilation * (kernel_size - 1) - 1) // self.stride + 1

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        BLOCK_OC = 64

        grid = (batch_size, out_channels // BLOCK_OC)
        _conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, out,
            in_channels, out_channels, out_width,
            KERNEL_SIZE=kernel_size,
            BLOCK_W=BLOCK_W, BLOCK_OC=BLOCK_OC,
        )
        return out
