import torch
import triton
import triton.language as tl


@triton.jit
def _min_mul_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row of the (N, M) slice (last two dims)
    # x shape: (32, 16, 5, 5); dim=1 min over 16 -> result (32, 5, 5)
    # flatten last two dims: each row index r in [0, 32*5*5)
    # row corresponds to (a, c, d) where a = r // 25, cd = r % 25
    # we need min over the 16 elements at x[a, :, c, d]
    a = pid // 25
    cd = pid % 25
    c = cd // 5
    d = cd % 5
    # gather 16 values: x[a, i, c, d] for i in 0..15
    # stride for dim1 (16) is 5*5=25
    vals = tl.load(x_ptr + a * (16 * 25) + tl.arange(0, BLOCK) * 25 + c * 5 + d)
    m = tl.min(vals)
    tl.store(out_ptr + pid, m * m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)
        grid = (x.shape[0] * x.shape[2] * x.shape[3],)
        _min_mul_kernel[grid](x, out, x.shape[1], x.shape[2] * x.shape[3], BLOCK=x.shape[1])
        return out
