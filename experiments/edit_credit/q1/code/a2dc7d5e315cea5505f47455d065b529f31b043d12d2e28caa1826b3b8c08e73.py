import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_where_kernel(X, W, OUT,
                        total_elements, HW, C,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    # Each program handles a strided set of blocks
    block_start = pid * BLOCK_SIZE
    # Total blocks needed
    total_blocks = tl.cdiv(total_elements, BLOCK_SIZE)

    for block_idx in tl.range(0, total_blocks, npg):
        linear_start = block_idx * BLOCK_SIZE
        offsets = linear_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < total_elements

        # Compute channel index from linear offset
        # Flattened (M, C, H, W): linear = ((m * C + c) * HW + hw)
        # c = (linear // HW) % C
        c_idx = (offsets // HW) % C
        w_val = tl.load(W + c_idx, mask=mask, other=0.0)

        x_val = tl.load(X + offsets, mask=mask, other=0.0)
        result = tl.where(x_val > 0, x_val, x_val * w_val)
        tl.store(OUT + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=slope)
        self.num_parameters = num_parameters

    def forward(self, x):
        x_shape = x.shape
        x_flat = x.reshape(-1)
        total_elements = x_flat.numel()
        HW = x_shape[-1] * x_shape[-2]  # H * W
        C = self.num_parameters

        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (256,)

        _prelu_where_kernel.grid(grid)(
            x_flat, self.prelu.weight, out_flat,
            total_elements, HW, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.reshape(x_shape)
