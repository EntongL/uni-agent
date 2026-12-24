import torch
import triton
import triton.language as tl


@triton.jit
def _tril_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is (N, N) contiguous; out is (N, N) contiguous
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    keep = cols <= row
    vals = tl.where(keep, vals, 0.0)
    tl.store(out_ptr + row * N + cols, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # x is (1, channel, height, width); tril applied on last two dims
        out = torch.empty_like(x)
        N = shape[-1]
        M = shape[-2]
        total = shape[0] * shape[1]
        grid = (total * M,)
        _tril_kernel[grid](x, out, N, BLOCK=N)
        # unbind along dim=1 -> tuple of (1, height, width) tensors
        return tuple(out.unbind(dim=1))
