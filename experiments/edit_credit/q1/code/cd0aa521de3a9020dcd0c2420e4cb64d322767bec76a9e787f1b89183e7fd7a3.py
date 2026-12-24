import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_2d_kernel(x_ptr, y_ptr, out_ptr, M, N,
                        BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    offs = rm[:, None] * N + rn[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    res = tl.where(x == y, 1.0, 0.0)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x32 = x.to(torch.float32)
        y32 = y.to(torch.float32)
        M = x32.shape[0]
        N = x32.shape[1]
        out = torch.empty((M, N), dtype=torch.float32, device=x32.device)
        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _eq_clamp_2d_kernel[grid](x32, y32, out, M, N, BM=BM, BN=BN)
        return out
