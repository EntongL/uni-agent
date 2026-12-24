import torch
import triton
import triton.language as tl


@triton.jit
def _addcmul_std_kernel(X, OUT, R, HW, S, ROWS, TILE: tl.constexpr, RB: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    # each program owns ROWS rows, looping by stride nprogs*ROWS
    for base in range(pid * ROWS, S, nprogs * ROWS):
        row_base = X + base
        out_base = OUT + base
        x = tl.load(row_base + tl.arange(0, TILE), mask=tl.arange(0, TILE) < R, other=0.0).to(tl.float32)
        mean = tl.sum(x) / R.to(tl.float32)
        d = x - mean
        var = tl.sum(d * d) / (R - 1).to(tl.float32)
        std = tl.sqrt(var)
        tl.store(out_base + tl.arange(0, TILE), std + std * x, mask=tl.arange(0, TILE) < R)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        R = C
        HW = H * W
        S = B * C * HW
        out = torch.empty_like(x)
        ROWS = B
        TILE = triton.next_power_of_2(R)
        _addcmul_std_kernel[(256,)](x, out, R, HW, S, ROWS, TILE=TILE, RB=R)
        return out
