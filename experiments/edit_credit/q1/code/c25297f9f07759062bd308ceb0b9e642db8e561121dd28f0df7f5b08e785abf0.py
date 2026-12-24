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
    OBLK: tl.constexpr,
):
    # one program handles one (b, c) row: compute O pooled values, write to both stack slots
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)

    o = tl.arange(0, OBLK)
    w = tl.arange(0, WBLK)

    # adaptive avg pool1d: out[b,c,o] = mean over [floor(o*W/O), ceil((o+1)*W/O))
    start = (o * W) // O
    end = ((o + 1) * W) // O

    xbase = X + (pid_b * C + pid_c) * W
    # OUT shape (2, B, C, O); slot0 offset = (b*C+c)*O ; slot1 offset = B*C*O + (b*C+c)*O
    slot0 = OUT + (pid_b * C + pid_c) * O
    slot1 = OUT + (B * C * O) + (pid_b * C + pid_c) * O

    omask = o < O
    ssum = tl.zeros((OBLK,), dtype=X.dtype.element_ty)
    cnt = tl.zeros((OBLK,), dtype=X.dtype.element_ty)

    for k in tl.static_range(0, WBLK):
        wcol = k * OBLK + w
        s = start[:, None] + wcol[None, :]
        e = end[:, None] + wcol[None, :]
        mask = (wcol[None, :] < W) & (s < e)
        vals = tl.load(xbase + s, mask=mask, other=0.0)
        cnt += tl.sum(tl.where(mask, 1.0, 0.0), 1)
        ssum += tl.sum(vals, 1)

    avg = ssum / cnt
    tl.store(slot0 + o, avg, mask=omask)
    tl.store(slot1 + o, avg, mask=omask)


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

        OBLK = triton.next_power_of_2(O)
        WBLK = triton.next_power_of_2(W)

        grid = (B, C)
        _pool_stack_kernel[grid](x, out, B, C, W, O, WBLK, OBLK)
        return out
