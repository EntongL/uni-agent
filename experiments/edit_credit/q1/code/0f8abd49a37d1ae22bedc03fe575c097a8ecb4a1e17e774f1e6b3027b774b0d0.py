import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    X, Y, Out,
    M, N, K,
    stride_xm, stride_xk,
    stride_yk, stride_yn,
    stride_om, stride_on,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = X + (rm[:, None] * stride_xm + rk[None, :] * stride_xk)
    b_ptrs = Y + (rk[:, None] * stride_yk + rn[None, :] * stride_yn)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BK * stride_xk
        b_ptrs += BK * stride_yk

    acc = tl.fmod(acc, 2.0)

    o_ptrs = Out + (rm[:, None] * stride_om + rn[None, :] * stride_on)
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty))


def _cdiv(a, b):
    return (a + b - 1) // b


def _run(x, y):
    dev = x.device
    dt = x.dtype
    M, K = x.shape
    _, N = y.shape

    BM, BN = 64, 128
    if N <= 64:
        BN = 64
    if N <= 16:
        BN = 16
    if M <= 16:
        BM = 16
    BK = 64 if K >= 64 else 32

    xc = x if (x.stride(1) == 1 and x.stride(0) == K) else x.contiguous()
    yc = y if (y.stride(1) == 1 and y.stride(0) == N) else y.contiguous()
    xs = xc.stride()
    ys = yc.stride()

    out = torch.empty((M, N), device=dev, dtype=dt)
    os = out.stride()
    grid = (_cdiv(M, BM) * _cdiv(N, BN),)
    _mm_fmod_kernel[grid](
        xc, yc, out,
        M, N, K,
        xs[0], xs[1],
        ys[0], ys[1],
        os[0], os[1],
        BM=BM, BN=BN, BK=BK,
        GROUP_M=8,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _run(x, y)


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(128, 1024)
    return [x, y]


def get_init_inputs():
    return []
