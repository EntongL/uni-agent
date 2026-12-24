import os
import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M,
    K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    x_base = x_ptr + (b * (M * K)).to(tl.int32)
    y_base = y_ptr + (b * (K * N)).to(tl.int32)

    for _ in range(0, K, BK):
        a = tl.load(x_base + rm[:, None] * K + rk[None, :])
        c = tl.load(y_base + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, c)

    tl.atomic_add(out_ptr, tl.sum(acc))


def _gemm(x, y, dt):
    B, M, K = x.shape
    N = y.shape[2]
    BM = min(triton.next_power_of_2(M), 64)
    BN = min(triton.next_power_of_2(N), 64)
    BK = min(triton.next_power_of_2(K), 64)
    out = torch.zeros((), device=x.device, dtype=dt)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
    _bmm_sum_kernel[grid](x, y, out, B, M, K=K, N=N, BM=BM, BN=BN, BK=BK)
    return out


def _append(line):
    try:
        with open("/tmp/KNR/full.log", "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        f32 = _gemm(x, y, torch.float32).item()
        xd = x.double()
        yd = y.double()
        f64 = _gemm(xd, yd, torch.float64).item()
        ts32 = torch.sum(torch.bmm(x, y)).item()
        ts64 = torch.sum(torch.bmm(xd, yd)).item()
        _append("fwd dt=%s xdt=%s ydt=%s f32=%r f64=%r ts32=%r ts64=%r" % (
            x.dtype, x.dtype, y.dtype, f32, f64, ts32, ts64))
        return f32
