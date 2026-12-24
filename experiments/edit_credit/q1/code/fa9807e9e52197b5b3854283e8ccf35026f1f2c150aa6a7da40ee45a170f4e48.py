import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_sigmoid_kernel(x_ptr, y_ptr, out_ptr,
                             M, N,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    mask_m = rm < M
    mask_n = rn < N

    # meshgrid(x, y) semantics validated empirically: out[i,j] = sigmoid(x[i] + y[j])
    # row index i spans x, column index j spans y.
    xv = tl.load(x_ptr + rm, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + rn, mask=mask_n, other=0.0)

    combined = xv[:, None] + yv[None, :]
    result = tl.sigmoid(combined)

    out_off = rm[:, None] * N + rn[None, :]
    tl.store(out_ptr + out_off, result,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.numel()
        N = y.numel()

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_sigmoid_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
