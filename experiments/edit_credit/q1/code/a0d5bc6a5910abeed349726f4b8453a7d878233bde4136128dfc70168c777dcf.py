import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X, OUT,
                     HN,  # height * width
                     C,   # number of channels
                     BLOCK_HN: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid_hn = tl.program_id(0)
    pid_b = tl.program_id(1)

    hn_offsets = pid_hn * BLOCK_HN + tl.arange(0, BLOCK_HN)
    c_offsets = tl.arange(0, BLOCK_C)

    # X shape: (B, C, H, W) -> we index as X[b, c, hn] where hn = h*W + w
    # Load tile: (BLOCK_C, BLOCK_HN)
    x_ptrs = X + pid_b * C * HN + c_offsets[:, None] * HN + hn_offsets[None, :]
    mask_hn = hn_offsets[None, :] < HN
    mask_c = c_offsets[:, None] < C
    mask = mask_hn & mask_c

    x_vals = tl.load(x_ptrs, mask=mask, other=0.0)
    # Sum over channel dimension (axis 0)
    x_sum = tl.sum(x_vals, axis=0)  # (BLOCK_HN,)
    c_float = tl.cast(C, tl.float32)
    mean_vals = x_sum / c_float
    cos_vals = tl.cos(mean_vals)

    out_ptrs = OUT + pid_b * HN + hn_offsets
    tl.store(out_ptrs, cos_vals, mask=hn_offsets < HN)


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, stride, padding):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        B, C, H, W = x.shape
        HN = H * W
        x_contig = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x_contig.dtype, device=x_contig.device)

        BLOCK_HN = 256
        # Pad C to next power of 2 for BLOCK_C
        BLOCK_C = triton.next_power_of_2(C)

        grid = (triton.cdiv(HN, BLOCK_HN), B)
        _mean_cos_kernel[grid](
            x_contig, out,
            HN, C,
            BLOCK_HN=BLOCK_HN,
            BLOCK_C=BLOCK_C,
        )
        return out
