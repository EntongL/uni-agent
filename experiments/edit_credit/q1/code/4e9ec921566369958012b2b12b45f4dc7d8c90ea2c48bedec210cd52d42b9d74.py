import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, size, BLOCK: tl.constexpr):
    # each program handles one batch element of size x size matrix
    batch = tl.program_id(0)
    base = x_ptr + batch * size * size
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < size) & (cols[None, :] < size)
    x = tl.load(base + rows[:, None] * size + cols[None, :], mask=mask, other=0.0)
    # keep lower triangle (diagonal=0), zero above
    tri_mask = rows[:, None] >= cols[None, :]
    x = tl.where(tri_mask & mask, x, 0.0)
    # sign
    result = tl.sign(x)
    tl.store(out_ptr + batch * size * size + rows[:, None] * size + cols[None, :],
             result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        size = self.input_size
        BLOCK = 16
        grid = (x.shape[0],)
        _tril_sign_kernel[grid](x, out, size, BLOCK=BLOCK)
        return out
