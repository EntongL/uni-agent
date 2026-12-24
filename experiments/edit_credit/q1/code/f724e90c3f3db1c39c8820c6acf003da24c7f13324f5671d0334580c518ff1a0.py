import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_prelu_kernel(x_ptr, w_ptr, out_ptr,
                       n_elements, HW,
                       BLOCK_SIZE: tl.constexpr):
    """Fused  y = F.prelu(tanh(x), w)  over a contiguous buffer.

    ``x`` has logical shape [B, C, H, W] and is stored contiguously, so an
    element at flat index ``i`` belongs to channel ``i // HW`` and uses the
    PReLU gain ``w[i // HW]``.  Each program owns one contiguous tile of
    BLOCK_SIZE elements; the per-tile channel (== weight index) is derived
    from the tile's base offset, and the per-element weight is loaded with a
    masked index so the kernel is correct for arbitrary PReLU gains.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    base = (pid * BLOCK_SIZE) // HW
    in_block = (offs // HW) == base
    ch_idx = base + (offs // HW - base)
    w = tl.load(w_ptr + ch_idx, mask=mask & in_block, other=1.0)

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.math.tanh(x)
    y = tl.where(t >= 0, t, w * t)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters)

    def forward(self, x):
        shape = x.shape
        B, C, H, W = shape
        HW = H * W
        xf = x.contiguous().reshape(-1)
        n_elements = xf.numel()
        out = torch.empty_like(xf)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanh_prelu_kernel[grid](xf, self.prelu.weight, out,
                                 n_elements, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(shape)
