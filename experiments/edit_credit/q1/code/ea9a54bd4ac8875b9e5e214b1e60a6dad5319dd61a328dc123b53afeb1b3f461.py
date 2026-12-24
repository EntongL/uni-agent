import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_where_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    r = tl.maximum(x, 0.0)                    # torch.relu(x)
    r2 = tl.where(r > 0.5, r, r * 2.0)        # torch.where(r > 0.5, r, r * 2)
    tl.store(out_ptr + offsets, r2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        # Fixed BLOCK_SIZE chosen so grid stays far below the 65535-program cap.
        # Loop tiles with a single fused tile when the tensor fits one program's worth;
        # otherwise one program per BLOCK_SIZE chunk. Reference shape is small (<= 8192).
        BLOCK_SIZE = 256
        # Guard against absurdly large single-dim tensors without using built-ins:
        # if n_elements exceeds the cap at this block size, fall back to a larger block.
        cap_programs = 65535
        while (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE > cap_programs:
            BLOCK_SIZE = BLOCK_SIZE * 2
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _relu_where_kernel[(nprog,)](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
