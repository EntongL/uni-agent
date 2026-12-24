import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_where_kernel(X_ptr, W_ptr, OUT_ptr,
                        total_elements,
                        HW,
                        C,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < total_elements

    x_vals = tl.load(X_ptr + offsets, mask=mask)

    # channel index for flattened (M, C, HW) layout: c = (flat_idx // HW) % C
    c_idx = (offsets // HW) % C

    w_vals = tl.load(W_ptr + c_idx, mask=mask)

    result = tl.where(x_vals > 0, x_vals, w_vals * x_vals)

    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = num_parameters
        self.slope = slope
        self.weight = nn.Parameter(torch.full((num_parameters,), float(slope), dtype=torch.float32))

    def forward(self, x):
        M, C, H, W = x.shape
        HW = H * W
        total_elements = M * C * HW
        x_flat = x.contiguous().view(-1)
        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)

        _prelu_where_kernel[grid](
            x_flat, self.weight, out_flat,
            total_elements, HW, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.view(M, C, H, W)
