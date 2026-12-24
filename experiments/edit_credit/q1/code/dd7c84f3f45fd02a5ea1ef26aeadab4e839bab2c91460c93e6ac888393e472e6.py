import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # x: (N, C, H, W) uint8
    # out: (N, H, W, C) uint8
    # out[n, h, w, c] = x[n, c, h, w] ^ x[n, (c+1)%C, h, w]
    n = tl.program_id(0)
    hw = tl.program_id(1)

    # each program handles one (n, h, w) row of C channels
    h = hw // W
    w = hw % W

    c = tl.arange(0, BLOCK)
    mask = c < C
    # x[n, c, h, w]
    val = tl.load(x_ptr + ((n * C + c) * H + h) * W + w, mask=mask, other=0)
    # x[n, (c+1)%C, h, w]
    c_next = (c + 1) % C
    val_next = tl.load(x_ptr + ((n * C + c_next) * H + h) * W + w, mask=mask, other=0)
    res = val ^ val_next
    tl.store(out_ptr + ((n * H + h) * W + w) * C + c, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        out = torch.empty((N, H, W, C), dtype=x.dtype, device=x.device)
        grid = (N, H * W)
        _permute_bitwise_xor_kernel[grid](
            x, out, N, C, H, W, BLOCK=4,
        )
        return out
