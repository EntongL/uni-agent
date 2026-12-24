import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr):
    # x shape: (batch, 3, 64, 64)
    # other shape: (1, 64, 64)
    # For each batch b and position (i,j) in 64x64:
    #   result[b, i, j] = bitwise_xor(prod(x[b,0,i,j], x[b,1,i,j], x[b,2,i,j]), other[i,j])
    # Output shape: (batch, 64, 64)
    b = tl.program_id(0)
    # Each program handles one batch element's 64x64 = 4096 outputs
    idx = tl.arange(0, 4096)
    # x is (batch, 3, 64, 64), flattened: x[b, k, i*64+j] is at offset b*3*4096 + k*4096 + idx
    x0 = tl.load(x_ptr + b * 3 * 4096 + 0 * 4096 + idx)
    x1 = tl.load(x_ptr + b * 3 * 4096 + 1 * 4096 + idx)
    x2 = tl.load(x_ptr + b * 3 * 4096 + 2 * 4096 + idx)
    prod_val = x0 * x1 * x2
    other_val = tl.load(other_ptr + idx)
    # bitwise_xor on int64
    result = tl.inline_asm_elementwise(
        asm="xor $0, $1, $2;",
        constraints="=l,l,l",
        args=[prod_val.to(tl.int64), other_val.to(tl.int64)],
        dtype=tl.int64,
        is_pure=True,
        pack=1,
    ).to(tl.float32)
    tl.store(out_ptr + b * 4096 + idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        batch = x.shape[0]
        out = torch.empty((batch, 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(batch,)](x, self.other, out)
        return out
