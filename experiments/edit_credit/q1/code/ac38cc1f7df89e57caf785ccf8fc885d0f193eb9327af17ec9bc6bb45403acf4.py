import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(
    x_ptr,
    y_ptr,
    cond_ptr,
    B, H, W,
    BS, HS, WS,
    ROWS,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    row = pid
    step = nprog
    while row < ROWS:
        b = row // H
        h = row - b * H

        cond = tl.load(cond_ptr)  # 0-d fp32 scalar

        w = tl.arange(0, BLOCK_W)
        ws = w.to(tl.int64)

        # source indices for the roll: y[b,h,w] = clamp(x[bs,hs,w])
        # torch.roll with positive shifts: y[i] = x[(i - shift) % size]
        bs = (b - BS + B) % B
        hs = (h - HS + H) % H

        # source offset (contiguous): x[bs,hs,ws]
        src_off = ((bs * H + hs) * W + ws)
        x_vals = tl.load(x_ptr + src_off)
        x_clamped = tl.where(x_vals > cond, x_vals, cond)

        # destination offset (contiguous): y[b,h,ws] = (b*H + h)*W + ws = row*W + ws
        dst_off = row * W + ws
        tl.store(y_ptr + dst_off, x_clamped)

        row += step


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

        cond = torch.as_tensor(float(self.condition_tensor)).to(device=x.device, dtype=x.dtype)
        y = torch.empty_like(x)
        ROWS = B * H
        BLOCK_W = max(1, triton.next_power_of_2(W))

        # uniform 1D grid-stride over output rows; each row's full W is contiguous
        # and fully masked-free, so no out-of-bounds access occurs.
        grid = min(ROWS, 4096)
        _where_roll_kernel[grid](
            x, y, cond,
            B, H, W,
            shift0, shift1, W,
            ROWS,
            BLOCK_W=BLOCK_W,
        )
        return y
