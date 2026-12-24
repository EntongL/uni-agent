import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    N, H, W,
    C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # x: (N, C, H, W) uint8
    # permuted[n, h, w, c] = x[n, c, h, w]
    # out = permuted ^ roll(permuted, shifts=1, dims=1)
    # roll shifts forward: rolled[n,h,w,c] = permuted[n,(h-1)%H,w,c] = x[n,c,(h-1)%H,w]
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, c, (h-1)%H, w]
    n = tl.program_id(0)
    h = tl.program_id(1)
    w0 = tl.program_id(2) * BLOCK_W

    h_prev = (h - 1) % H

    w = w0 + tl.arange(0, BLOCK_W)
    wmask = w < W
    c = tl.arange(0, C)
    val = tl.load(x_ptr + ((n * C + c)[:, None] * H + h) * W + w[None, :],
                  mask=wmask[None, :], other=0)
    val_prev = tl.load(x_ptr + ((n * C + c)[:, None] * H + h_prev) * W + w[None, :],
                       mask=wmask[None, :], other=0)
    res = val ^ val_prev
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
            x, out, N, H, W, C=C, BLOCK_W=BLOCK_W,
        )
        return out
