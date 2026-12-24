import torch
import triton
import triton.language as tl


@triton.jit
def _relu_eq_kernel(x_ptr, y_ptr, out_ptr, M, N,
                    BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    off = rm[:, None] * N + rn[None, :]
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    xv = tl.load(x_ptr + off, mask=msk, other=0.0)
    yv = tl.load(y_ptr + off, mask=msk, other=0.0)
    xv = tl.maximum(xv, 0.0)
    eq = (xv == yv)
    tl.store(out_ptr + off, eq, mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.bool)
        M, N = x.shape[0], x.shape[1]
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _relu_eq_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
