import torch
import triton
import triton.language as tl


@triton.jit
def _tril_unbind_kernel(x_ptr, out_ptr, M, N, C, BLOCK: tl.constexpr):
    # x: (1, C, M, N) contiguous
    # out: (C, 1, M, N) contiguous  (result of unbind along dim=1)
    # program_id(0) = c (channel), program_id(1) = r (row in M)
    c = tl.program_id(0)
    r = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # input base for plane c, row r
    in_base = c * M * N + r * N
    vals = tl.load(x_ptr + in_base + cols, mask=mask, other=0.0)
    keep = cols <= r
    vals = tl.where(keep, vals, 0.0)
    # output layout (C, 1, M, N): element (c, 0, r, col)
    out_base = c * M * N + r * N
    tl.store(out_ptr + out_base + cols, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[1]
        M = shape[2]
        N = shape[3]
        out = torch.empty((C, 1, M, N), dtype=x.dtype, device=x.device)
        grid = (C, M)
        _tril_unbind_kernel[grid](x, out, M, N, C, BLOCK=N)
        return tuple(out[i] for i in range(C))
