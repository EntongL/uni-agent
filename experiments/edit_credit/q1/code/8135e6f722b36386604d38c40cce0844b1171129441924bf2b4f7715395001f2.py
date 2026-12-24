import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_nan_to_num_kernel(
    X, OUT,
    C, M,
    MAXF, MINF,
    BLOCK_M: tl.constexpr,
):
    # 2D grid: (num_programs_n, num_programs_m)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M,), dtype=X.dtype.element_ty)
    for c in tl.range(C):
        base = (pid_n * C + c) * M
        x = tl.load(X + base + offs_m, mask=offs_m_mask, other=0.0)
        acc += x

    # nan_to_num default: nan -> 0, posinf -> finfo.max, neginf -> finfo.min
    is_nan = acc != acc
    acc = tl.where(is_nan, 0.0, acc)
    acc = tl.where(acc > MAXF, MAXF, acc)
    acc = tl.where(acc < MINF, MINF, acc)

    out_base = pid_n * M
    tl.store(OUT + out_base + offs_m, acc, mask=offs_m_mask)


# torch.finfo-equivalent (max, min) for the floating dtypes this op supports.
_FINFO_BOUNDS = {
    torch.float32: (3.4028234663852886e38, -3.4028234663852886e38),
    torch.float16: (65504.0, -65504.0),
    torch.bfloat16: (3.3895313892515355e38, -3.3895313892515355e38),
    torch.float64: (1.7976931348623157e308, -1.7976931348623157e308),
}


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        M = H * W
        x2 = x.reshape(N, C, M)
        out = torch.empty((N, 1, H, W), dtype=x.dtype, device=x.device)
        out2 = out.reshape(N, M)

        MAXF, MINF = _FINFO_BOUNDS[x.dtype]

        BLOCK_M = 256
        grid = (N, triton.cdiv(M, BLOCK_M))
        _sum_nan_to_num_kernel[grid](
            x2, out2, C, M, MAXF, MINF,
            BLOCK_M=BLOCK_M,
        )
        return out
