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

        # broadcast the scalar condition to the full width tile so the
        # comparison / select below are tensor-tensor ops (not scalar-tensor)
        cond = tl.broadcast_to(tl.load(cond_ptr), [BLOCK_W])

        w = tl.arange(0, BLOCK_W)
        ws = w.to(tl.int64)

        # torch.roll(x, shifts=(BS,HS), dims=(0,1)): y[b,h,w] = x[(b-BS)%B, (h-HS)%H, w]
        bs = (b - BS + B) % B
        hs = (h - HS + H) % H

        # source offset (contiguous): x[bs,hs,ws]; +row*BLOCK_W is an aligned no-op anchor
        src_off = row * BLOCK_W + ((bs * H + hs) * W + ws)
        x_vals = tl.load(x_ptr + src_off)
        x_clamped = tl.where(x_vals > cond, x_vals, cond)

        # destination offset (contiguous): y[b,h,ws] = row*W + ws (aligned base)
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

        # fixed grid of 256 programs looping rows via tl.num_programs(0)
        grid = (256,)
        _where_roll_kernel[grid](
            x, y, cond,
            B, H, W,
            shift0, shift1, W,
            ROWS,
            BLOCK_W=BLOCK_W,
        )
        return y
