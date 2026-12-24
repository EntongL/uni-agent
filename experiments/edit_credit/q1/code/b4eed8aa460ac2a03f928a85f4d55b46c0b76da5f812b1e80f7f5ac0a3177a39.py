import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_pt_kernel(
    X_ptr,
    OUT_ptr,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    cm = tl.arange(0, BLOCK_N)

    mask_m = rm < N
    mask_n = rn < N
    mask_cm = cm < N
    mask_mn = mask_m[:, None] & mask_n[None, :]
    mask_cm_full = mask_cm[None, :]

    # row i of P is x[:, i]; x * P^T element (i, j) = sum_c x[i, c] * x[j, c]
    a = tl.load(X_ptr + rm[:, None] * N + cm[None, :], mask=mask_m[:, None] & mask_cm[None, :])
    b = tl.load(X_ptr + cm[:, None] * N + rm[None, :], mask=mask_cm_full & mask_mn)
    tl.store(OUT_ptr + rm[:, None] * N + rn[None, :], a * b, mask=mask_mn)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BM = 64
        BN = 64
        grid = (triton.cdiv(N, BM), triton.cdiv(N, BN))
        _mul_pt_kernel[grid](x, out, N, BLOCK_M=BM, BLOCK_N=BN)

        return out
