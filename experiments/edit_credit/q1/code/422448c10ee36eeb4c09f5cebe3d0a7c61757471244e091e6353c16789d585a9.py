import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_multiply_kernel(
    X_ptr,            # *f32 : (B, D)
    IDX_ptr,          # *i64/i32 : (B, K)
    MULT_ptr,         # *f32 : (K,)
    OUT_ptr,          # *f32 : (B, K)
    B, D, K,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)

    kb = tl.program_id(1)
    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = offs_k < K

    idxs = tl.load(IDX_ptr + b * K + offs_k, mask=kmask, other=0)
    vals = tl.load(X_ptr + b * D + idxs, mask=kmask, other=0.0)
    mults = tl.load(MULT_ptr + offs_k, mask=kmask, other=0.0)
    res = vals * mults
    tl.store(OUT_ptr + b * K + offs_k, res, mask=kmask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))

    def forward(self, x, indices):
        B, D = x.shape
        K = indices.shape[1]
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        # grid over batches and chunks of K (K small -> 1 chunk typically)
        grid = (B, triton.cdiv(K, BLOCK_K))
        _gather_multiply_kernel[grid](x, indices, self.multiplier, out, B, D, K, BLOCK_K=BLOCK_K)
        return out
