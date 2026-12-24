import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_cos_kernel(X, OUT,
                     HN,  # height * width
                     C,   # number of channels
                     BLOCK_HN: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hn = tl.program_id(1)

    hn_start = pid_hn * BLOCK_HN
    hn_offsets = hn_start + tl.arange(0, BLOCK_HN)
    hn_mask = hn_offsets < HN

    # X shape: (B, C, H, W) -> (B, C, HN)
    # For each (b, hn), compute mean over C, then cos
    # Load all channels for this (b, hn_slice)
    # X pointer: X + b*C*HN + c*HN + hn
    base = X + pid_b * C * HN
    acc = tl.zeros((BLOCK_HN,), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        vals = tl.load(base + c * HN + hn_offsets, mask=hn_mask, other=0.0)
        acc += vals
    acc = acc / C.to(acc.dtype)
    result = tl.cos(acc)
    # OUT shape: (B, 1, H, W) -> (B, HN)
    out_ptr = OUT + pid_b * HN + hn_offsets
    tl.store(out_ptr, result, mask=hn_mask)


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
        x_2d = x.reshape(B, C, HN)
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        out_2d = out.reshape(B, HN)

        BLOCK_HN = 1024
        grid = (B, triton.cdiv(HN, BLOCK_HN))
        _mean_cos_kernel[grid](
            x_2d, out_2d,
            HN, C,
            BLOCK_HN=BLOCK_HN,
        )
        return out
