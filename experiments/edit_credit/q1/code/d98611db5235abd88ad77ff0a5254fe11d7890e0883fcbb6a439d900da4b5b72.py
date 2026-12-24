import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK_W: tl.constexpr,
):
    # x: (N, C, H, W) uint8
    # permuted[n, h, w, c] = x[n, c, h, w]
    # out = permuted ^ permuted.roll(shifts=1, dims=1)  (roll along H)
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h+1)%H, w]
    n = tl.program_id(0)
    h = tl.program_id(1)
    w_start = tl.program_id(2) * BLOCK_W

    h_next = (h + 1) % H

    for w0 in range(w_start, W, BLOCK_W):
        w = w0 + tl.arange(0, BLOCK_W)
        wmask = w < W
        c = tl.arange(0, C)
        # x[n, c, h, w] : (C, BLOCK_W)
        val = tl.load(x_ptr + ((n * C + c)[:, None] * H + h) * W + w[None, :],
                      mask=wmask[None, :], other=0)
        val_next = tl.load(x_ptr + ((n * C + c)[:, None] * H + h_next) * W + w[None, :],
                           mask=wmask[None, :], other=0)
        res = val ^ val_next
        # out[n, h, w, c] : (BLOCK_W, C)
        tl.store(out_ptr + ((n * H + h) * W + w[:, None]) * C + c[None, :],
                 tl.trans(res), mask=wmask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        BLOCK_W = 64
        grid = (N, H, W // BLOCK_W)
        _permute_bitwise_xor_kernel[grid](
            x, out, N, C, H, W, BLOCK_W=BLOCK_W,
        )
        return out
