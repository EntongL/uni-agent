import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x_ptrs = X_ptr + row * N + cols
    x_vals = tl.load(x_ptrs, mask=mask, other=float('-inf'))
    x_max = tl.max(x_vals, axis=0)
    # deg2rad: x * pi / 180
    out_val = x_max * (3.14159265358979323846 / 180.0)
    tl.store(OUT_ptr + row, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        OUT = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_deg2rad_kernel[(M,)](x, OUT, M, N, BLOCK_N=BLOCK_N)
        return OUT
