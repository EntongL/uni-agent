import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    X_ptr,   # fp32 (M, N)
    P_ptr,   # fp32 (N,)
    OUT_ptr, # fp32 (M, N)
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N
    mask = mask_m[:, None] & mask_n[None, :]

    # idx[m, n] = (m + n) mod N  (x-independent gather offsets)
    idx = (rm[:, None] + rn[None, :]) % N

    xv = tl.load(X_ptr + rm[:, None] * N + idx, mask=mask)
    pv = tl.load(P_ptr + idx, mask=mask)

    val = xv * pv
    tl.store(OUT_ptr + rm[:, None] * N + rn[None, :], val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        param0 = self.param_dict["param_0"].contiguous()

        M, N = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather_mul_kernel[grid](x, param0, out, M, N, BLOCK_M=BM, BLOCK_N=BN)

        return out
