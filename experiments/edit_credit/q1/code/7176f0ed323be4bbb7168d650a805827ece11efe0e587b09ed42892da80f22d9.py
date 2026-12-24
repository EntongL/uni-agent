import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr,
    y_ptr,
    cond,
    B, H, W,
    SB, SH, SW,
    SB0, SH0, SW0,
    BS, HS, WS,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // W
    b = row // H
    h = row % H

    # destination indices (this program's row)
    w = tl.arange(0, BLOCK_W)
    mask = w < W
    ws = w.to(tl.int64)

    # source indices for the roll: y[b,h,w] = clamp(x[bs,hs,w])
    # torch.roll with positive shifts: y[i] = x[(i - shift) % size]
    bs = (b - BS + B) % B
    hs = (h - HS + H) % H

    # source offset = bs*SB + hs*SH + ws*SW  (contiguous => SB0=H*W, SH0=W, SW0=1)
    src_off = bs.to(tl.int64) * SB0 + hs.to(tl.int64) * SH0 + ws * SW0
    x_vals = tl.load(x_ptr + src_off, mask=mask)
    x_clamped = tl.where(x_vals > cond, x_vals, cond)

    # destination offset (contiguous): ((b*H + h)*W + w)
    dst_off = ((b.to(tl.int64) * H + h.to(tl.int64)) * W + ws) * SW
    tl.store(y_ptr + dst_off, x_clamped, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        shift0 = int(self.shift[0]) % B
        shift1 = int(self.shift[1]) % H

        y = torch.empty_like(x)
        BLOCK_W = max(1, triton.next_power_of_2(W))

        # one program per output row; loop rows via tl.num_programs(0)
        grid = (B * H,)
        _where_roll_kernel[grid](
            x, y,
            self.condition_tensor,
            B, H, W,
            x.stride(0), x.stride(1), x.stride(2),
            B * H * W, H * W, 1,
            shift0, shift1, W,
            BLOCK_W=BLOCK_W,
        )
        return y
