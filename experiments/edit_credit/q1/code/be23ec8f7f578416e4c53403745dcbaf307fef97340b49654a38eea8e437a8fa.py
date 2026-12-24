import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_silu_kernel(X, Out, n_elements, threshold, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_elements = block_start + tl.arange(0, BLOCK_SIZE)
    block_mask = block_elements < n_elements
    x_vals = tl.load(X + block_elements, mask=block_mask, other=0.0)
    sigmoid_x = tl.sigmoid(x_vals)
    silu_vals = x_vals * sigmoid_x
    masked_out = tl.where(x_vals > threshold, silu_vals, x_vals)
    tl.store(Out + block_elements, masked_out, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold):
        super().__init__()
        self.input_dim = int(input_dim)
        self.threshold = float(threshold)

    def forward(self, x_in):
        orig_shape = x_in.shape
        flat_in = x_in.contiguous().view(-1)
        n_elements = flat_in.numel()
        flat_out = torch.empty_like(flat_in)
        if n_elements > 0:
            numel_pow2 = triton.next_power_of_2(n_elements)
            if numel_pow2 <= 1024:
                BLOCK_SIZE = numel_pow2
            else:
                BLOCK_SIZE = 1024
            grid_size = triton.cdiv(n_elements, BLOCK_SIZE)
            _masked_silu_kernel[(grid_size,)](
                flat_in, flat_out, n_elements, self.threshold,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return flat_out.view(orig_shape)
