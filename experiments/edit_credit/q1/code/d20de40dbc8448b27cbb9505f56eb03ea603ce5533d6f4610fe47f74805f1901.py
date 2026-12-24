import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    X, INDICES, P, OUT,
    M, K,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask2d = mask_m[:, None] & mask_k[None, :]

    # Load scalar indices for each row
    idx_flat = tl.load(INDICES + offs_m, mask=mask_m, other=0)

    # Build a 2D gather-index tile: gather_col[m, k] = idx[m] if k is in this block
    gather_col = tl.where(mask_k[None, :], idx_flat[:, None], 0)

    # Gather x[m, idx[m]] for the full 2D tile
    ptr_x = X + offs_m[:, None] * K + gather_col
    x_vals = tl.load(ptr_x, mask=mask2d, other=0.0)

    # Load param tile
    p_vals = tl.load(P + offs_k, mask=mask_k, other=0.0)

    # Element-wise multiply
    out = x_vals * p_vals[None, :]

    # Store
    ptr_out = OUT + offs_m[:, None] * K + offs_k[None, :]
    tl.store(ptr_out, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M, K = x.shape
        param0 = self.param_dict["param_0"]
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _gather_mul_kernel[grid](
            x, indices, param0, out,
            M, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
