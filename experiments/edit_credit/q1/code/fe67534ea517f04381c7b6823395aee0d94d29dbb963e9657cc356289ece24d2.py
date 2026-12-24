import torch
import triton
import triton.language as tl


@triton.jit
def _per_row_gemm_v_count_kernel(
    Xp, Yp, Op,
    B, M, K, N,
    BS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)

    xb = Xp + (pid_b * M + pid_m) * K
    yb = Yp + pid_b * K * N

    rk = tl.arange(0, BS)
    rn = tl.arange(0, BS)
    kmask = rk < K
    nmask = rn < N

    acc = tl.zeros((BS,), dtype=tl.float32)
    for n0 in tl.range(0, N, BS):
        cn = n0 + rn
        ytile = tl.load(yb + rk[:, None] * N + cn[None, :],
                        mask=(rk < K)[:, None] & (cn < N)[None, :],
                        other=0.0)
        xtile = tl.load(xb + rk, mask=rk < K, other=0.0)
        acc += tl.sum(xtile[:, None] * ytile, 0)

    nz = tl.sum((acc != 0.0).to(tl.int32), 0)
    tl.store(Op + pid_b * M + pid_m, nz)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = list(tensor_shape)
        self.dim = int(dim)

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        B, M, K = x.shape
        N = y.shape[2]
        out = torch.zeros((B, M), device=x.device, dtype=torch.int64)
        BS = 32
        grid = (B, M)
        _per_row_gemm_v_count_kernel[grid](x, y, out, B, M, K, N, BS=BS)
        return out
