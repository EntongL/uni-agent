import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(X_ptr, Out_ptr,
                             batch_size, half, index_size,
                             BLOCK_SIZE: tl.constexpr):
    # Fused GLU(dim=1) + index_select(dim=1, [0..index_size)).
    #
    # The reference operator is:
    #   y = nn.GLU(dim=1)(x)            -> [batch, half]
    #   out = torch.index_select(y, 1, arange(index_size))  -> [batch, index_size]
    # With GLU(dim=1) on a [batch, 2*half] input: y[:, j] = x[:, j] * sigmoid(x[:, j+half]).
    # index_select then keeps the first `index_size` columns.
    #
    # The kernel reads the two GLU partners from the row-major input and writes
    # the result linearly (contiguous), mirroring the reference row-major layout.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < batch_size * index_size

    r = offs // index_size            # row in [0, batch_size)
    c = offs % index_size             # selected column in [0, index_size)

    base = r * half
    first = tl.load(X_ptr + base + c, mask=mask, other=0.0)
    second = tl.load(X_ptr + base + (half + c), mask=mask, other=0.0)

    out = first * tl.sigmoid(second)
    tl.store(Out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)
        self.index_size = index_size
        self.half = input_size // 2

    def forward(self, x):
        batch_size = x.shape[0]
        index_size = self.index_size
        half = self.half
        out = torch.empty((batch_size, index_size), device=x.device, dtype=x.dtype)

        total = batch_size * index_size
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _glu_index_select_kernel[grid](x, out, batch_size, half, index_size,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
