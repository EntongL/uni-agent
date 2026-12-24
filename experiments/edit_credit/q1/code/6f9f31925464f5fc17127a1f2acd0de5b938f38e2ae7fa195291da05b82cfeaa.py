import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr,            # *xf32, shape (B, D), row-major
    idx_ptr,          # *i32, shape (B, K), row-major (indices into D)
    mult_ptr,         # *xf32, shape (K,)
    out_ptr,          # *xf32, shape (B, K), row-major
    B, D, K,
    BLOCK_B: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program owns a (BLOCK_B x BLOCK_K) tile of the (B, K) output grid.
    b0 = tl.program_id(0) * BLOCK_B
    k0 = tl.program_id(1) * BLOCK_K

    offs_b = b0 + tl.arange(0, BLOCK_B)
    offs_k = k0 + tl.arange(0, BLOCK_K)

    b_mask = offs_b < B
    k_mask = offs_k < K
    mk2d = b_mask[:, None] & k_mask[None, :]

    # Gather column index for each (b, k) element: idx[b, k] in [0, D).
    idx_off = offs_b[:, None] * K + offs_k[None, :]
    gidx = tl.load(idx_ptr + idx_off, mask=mk2d, other=0).to(tl.int32)

    # Row base offset in x for each (b, gidx) element.
    x_off = offs_b[:, None].to(tl.int64) * D + gidx.to(tl.int64)
    xv = tl.load(x_ptr + x_off, mask=mk2d, other=0.0)

    # multiplier[k], broadcast across the batch axis of the tile.
    mv = tl.load(mult_ptr + offs_k, mask=k_mask, other=0.0)[None, :]
    res = xv * tl.broadcast_to(mv, (BLOCK_B, BLOCK_K))

    out_off = offs_b[:, None] * K + offs_k[None, :]
    tl.store(out_ptr + out_off, res, mask=mk2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))

    def forward(self, x, indices):
        x = x.contiguous()
        B, D = x.shape
        K = indices.shape[1]
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        # indices arrive as int (int64 from torch.randint); cast to int32 so the
        # pointer element stride matches the in-kernel load dtype. D fits int32.
        idx_view = indices.to(torch.int32).contiguous()
        multiplier = self.multiplier.to(x.dtype)

        BLOCK_K = triton.next_power_of_2(max(int(K), 1))
        BLOCK_B = min(triton.next_power_of_2(int(B)), 64)
        BLOCK_B = max(1, BLOCK_B)

        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(K, BLOCK_K))
        _gather_mul_kernel[grid](
            x, idx_view, multiplier, out,
            B, D, K,
            BLOCK_B=BLOCK_B, BLOCK_K=BLOCK_K,
        )
        return out
