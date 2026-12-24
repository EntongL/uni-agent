import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_flat(
    x_ptr,            # *xf32, shape (B, D), row-major
    idx_ptr,          # integer, shape (B, K), row-major (indices into D)
    mult_ptr,         # *xf32, shape (K,)
    out_ptr,          # *xf32, shape (B, K), row-major
    B, D, K, NE,      # NE = B*K total output elements
    BLOCK_E: tl.constexpr,
):
    # Flat elementwise view of the (B, K) output. Program p owns output
    # positions [p*BLOCK_E, (p+1)*BLOCK_E). Every out element is produced here.
    start = tl.program_id(0).to(tl.int32) * BLOCK_E
    offs_e = start + tl.arange(0, BLOCK_E)          # flat position in [0, NE)
    e_mask = offs_e < NE

    b = (offs_e // K)                               # batch row  in [0, B)
    k = (offs_e % K)                                # gathered col in [0, K)

    # gather column index idx[b, k] (integer dtype, cast to int32 for offsets)
    gidx = tl.load(idx_ptr + b * K + k, mask=e_mask, other=0).to(tl.int32)

    # source element x[b, gidx]
    src_off = b.to(tl.int64) * D + gidx.to(tl.int64)
    xv = tl.load(x_ptr + src_off, mask=e_mask, other=0.0)

    # multiplier[k]
    mv = tl.load(mult_ptr + k, mask=e_mask, other=0.0)

    res = xv * mv
    tl.store(out_ptr + offs_e, res, mask=e_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_indices, multiplier_size):
        super().__init__()
        self.multiplier = nn.Parameter(torch.randn(multiplier_size))

    def forward(self, x, indices):
        B, D = x.shape
        K = indices.shape[1]
        NE = B * K
        out = torch.empty((B, K), device=x.device, dtype=x.dtype)

        # keep operand dtypes aligned with the fp x payload for the multiply
        x32 = x.view(-1)
        mult = self.multiplier

        BLOCK_E = 16
        grid = (triton.cdiv(NE, BLOCK_E),)
        _gather_mul_flat[grid](
            x32, indices, mult, out,
            B, D, K, NE,
            BLOCK_E=BLOCK_E,
        )
        return out
