import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _prelu_where_fused(X_ptr, W_ptr, OUT_ptr,
                       HW, C,
                       total_elements,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    # channel index for flattened (N, C, H, W) tensor: (idx // HW) % C
    ch = (offsets // HW) % C
    w = tl.load(W_ptr + ch, mask=mask)

    result = tl.where(x > 0, x, w * x)
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = num_parameters
        # Initialize PReLU weights with slope (same as nn.PReLU init)
        self.weight = nn.Parameter(torch.full((num_parameters,), slope, dtype=torch.float32))

    def forward(self, x):
        x_shape = x.shape
        # x shape: (N, C, H, W) where C = num_parameters
        C = self.num_parameters
        # Flatten spatial dims: H*W
        HW = x_shape[2] * x_shape[3] if x.dim() == 4 else 1
        # Total elements
        total_elements = x.numel()

        x_flat = x.contiguous().view(-1)
        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _prelu_where_fused[grid](
            x_flat, self.weight, out_flat,
            HW, C,
            total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.view(x_shape)
