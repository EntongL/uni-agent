import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad1d_kernel(X, Y,
                       B, C, L, Lp,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    r = pid // Lp
    c = r // B
    b = r % B
    col0 = pid % Lp

    offs = col0 + tl.arange(0, BLOCK_SIZE)
    valid = offs < Lp
    in_range = (offs >= 2) & (offs < (L + 2))
    src = offs - 2

    # src valid index for loads (guard both ends)
    load_valid = valid & in_range
    src_clamped = tl.where(load_valid, src, 0)

    ptr = X + ((b * C + c) * L + src_clamped).to(tl.int64)
    x = tl.load(ptr, mask=load_valid, other=0.0)
    x = tl.maximum(x, 0.0)
    x = tl.where(in_range, x, 0.0)

    out_ptr = Y + ((b * C + c) * Lp + offs).to(tl.int64)
    tl.store(out_ptr, x, mask=valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, L = x.shape
        Lp = L + 4
        y = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = triton.next_power_of_2(Lp)
        total = B * C * Lp
        grid = (total,)
        _relu_pad1d_kernel[grid](x, y, B, C, L, Lp, BLOCK_SIZE=BLOCK_SIZE)
        return y
