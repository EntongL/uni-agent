import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_stack_kernel(
    X,
    OUT,
    B,
    C,
    W,
    O,
    WBLK: tl.constexpr,
):
    # one program handles one (b, c, o) pooled value; writes it to both stack slots
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    o = pid_o
    start = (o * W) // O
    end = ((o + 1) * W) // O

    xbase = X + (pid_b * C + pid_c) * W
    slot0 = OUT + (pid_b * C + pid_c) * O + o
    slot1 = OUT + (B * C * O) + (pid_b * C + pid_c) * O + o

    acc = tl.zeros((WBLK,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((WBLK,), dtype=X.dtype.element_ty)

    for k in tl.static_range(0, WBLK):
        wcol = start + k
        mask = wcol < end
        vals = tl.load(xbase + wcol, mask=mask, other=0.0)
        acc += vals
        cnt += tl.where(mask, 1.0, 0.0)

    avg = tl.sum(acc) / tl.sum(cnt)
    tl.store(slot0, avg)
    tl.store(slot1, avg)


class ModelNew(nn.Module):
    def __init__(self, in_channels, output_size):
        super().__init__()
        self.in_channels = in_channels
        self.output_size = output_size

    def forward(self, x):
        B, C, W = x.shape
        O = self.output_size
        x = x.contiguous()
        out = torch.empty((2, B, C, O), device=x.device, dtype=x.dtype)

        # window length = ceil(W/O); pad to power of two for the static loop
        win = (W + O - 1) // O
        WBLK = triton.next_power_of_2(win)

        grid = (B, C, O)
        _pool_stack_kernel[grid](x, out, B, C, W, O, WBLK)
        return out
