import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_isinf_kernel(X, OUT,
                      M, K_half,  # M rows, K_half = last_dim // 2
                      BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    row_start = tl.program_id(0) * BLOCK_M
    col_start = tl.program_id(1) * BLOCK_K

    rows = row_start + tl.arange(0, BLOCK_M)
    cols = col_start + tl.arange(0, BLOCK_K)

    x_base = X + rows[:, None] * (2 * K_half) + cols[None, :]
    x_a = tl.load(x_base)                          # x[..., :K_half]
    x_b = tl.load(x_base + K_half)                 # x[..., K_half:]

    sig = tl.sigmoid(x_b)
    prod = x_a * sig

    inf_mask = tl.isinf(prod)
    out_ptr = OUT + rows[:, None] * K_half + cols[None, :]
    tl.store(out_ptr, inf_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        last_dim = x.shape[-1]
        K_half = last_dim // 2
        # reshape leading dims to M rows
        shape = x.shape
        M = int(torch.numel(x) // last_dim)  # product of leading dims
        x_view = x.reshape(M, last_dim)

        out = torch.empty((M,) + shape[1:-1] + (K_half,),
                          device=x.device, dtype=torch.bool)
        out_view = out.reshape(M, K_half)

        BLOCK_M = 16
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K_half, BLOCK_K))
        _glu_isinf_kernel[grid](x_view, out_view, M, K_half,
                                BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out.reshape(shape[:-1] + (K_half,))
