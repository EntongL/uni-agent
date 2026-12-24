import torch
import triton
import triton.language as tl


@triton.jit
def _max_deg2rad_kernel(X_ptr, OUT_ptr,
                        M, N,
                        BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    # Load a block of size (1, BLOCK_N) for row pid_m
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_row = tl.load(X_ptr + pid_m * N + offs_n, mask=mask_n, other=float('-inf'))
    # Reduce max along N dimension
    x_max = tl.max(x_row, axis=0)
    # deg2rad: multiply by pi/180
    x_rad = x_max * (3.14159265358979323849 / 180.0)
    tl.store(OUT_ptr + pid_m, x_rad)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _max_deg2rad_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
