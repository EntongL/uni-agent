import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_scatter_kernel(
    x_ptr, indices_ptr, src_ptr, out_ptr,
    input_size, num_classes,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < input_size

    # load x row and apply softplus: log(1 + exp(x))
    x_row = tl.load(x_ptr + pid_b * input_size + offs, mask=mask)
    # softplus with numerical stability
    sp = tl.where(x_row > 20.0, x_row, tl.log(1.0 + tl.exp(x_row)))

    result = sp

    # For each c in 0..num_classes-1, scatter src[pid_b, c] to position indices[pid_b, c]
    # Later c overwrites earlier c for duplicate indices (matches torch.scatter semantics)
    for c in range(num_classes):
        idx_val = tl.load(indices_ptr + pid_b * num_classes + c)
        src_val = tl.load(src_ptr + pid_b * num_classes + c)
        sc_mask = (offs == idx_val) & mask
        result = tl.where(sc_mask, src_val, result)

    tl.store(out_ptr + pid_b * input_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes, dim):
        super().__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x, indices, src):
        batch_size = x.shape[0]
        input_size = x.shape[1]
        num_classes = indices.shape[1]

        out = torch.empty_like(x)

        BLOCK_SIZE = triton.next_power_of_2(input_size)

        _softplus_scatter_kernel[(batch_size,)](
            x, indices, src, out,
            input_size, num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
