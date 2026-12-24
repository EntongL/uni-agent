import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_unsqueeze_kernel(X, Out,
                                           B, C, W,
                                           BLOCK_W: tl.constexpr):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    x_ptr = X + (b * C + c) * W
    # Sum over width dimension in tiles
    _k_block_ptr = tl.arange(0, BLOCK_W)
    _k_remaining = W
    total = tl.zeros((BLOCK_W,), dtype=X.dtype.element_ty)
    offs = tl.arange(0, BLOCK_W)
    for start in range(0, W, BLOCK_W):
        mask = (start + offs) < W
        vals = tl.load(x_ptr + start + offs, mask=mask)
        total += vals
    avg = tl.sum(total) / W

    # Output shape: (B, C, 1, 1), so out[b, c, 0, 0] = avg
    out_ptr = Out + (b * C + c)
    tl.store(out_ptr, avg)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        out = torch.empty((B, C, 1, 1), dtype=x.dtype, device=x.device)
        BLOCK_W = triton.next_power_of_2(W)
        _adaptive_avg_pool1d_unsqueeze_kernel[(B * C,)](
            x, out, B, C, W,
            BLOCK_W=BLOCK_W,
        )
        return out
