import torch
import triton
import triton.language as tl


@triton.jit
def _split_sub_kernel(x_ptr, out_ptr, total, N, split_size, BLOCK: tl.constexpr):
    # x is [M, N]. out has the same [M, N] layout (flattened to total = M*N).
    # For each row, the difference d[c] = x[c] - x[c + split_size] for c < split_size.
    # The reference result is broadcast across the full row width, so every column
    # in a row holds d[col % split_size].
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    start = pid * BLOCK
    for base in range(start, total, stride):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        row = offs // N
        col = offs % N
        c = col % split_size
        a = tl.load(x_ptr + row * N + c, mask=mask, other=0.0)
        b = tl.load(x_ptr + row * N + split_size + c, mask=mask, other=0.0)
        tl.store(out_ptr + offs, a - b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size, num_splits):
        super(ModelNew, self).__init__()
        self.split_size = split_size
        self.num_splits = num_splits

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        total = M * N
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (256,)
        _split_sub_kernel[grid](x, out, total, N, self.split_size, BLOCK=BLOCK)
        return out
