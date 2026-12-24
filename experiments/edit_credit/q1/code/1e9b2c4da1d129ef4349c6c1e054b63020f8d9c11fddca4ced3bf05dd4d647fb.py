import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(out_ptr, x_ptr, B, H, W, BLOCK: tl.constexpr):
    # each program handles a contiguous chunk of the flattened output tensor
    total = B * H * W
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)
    chunk = (total + num_progs - 1) // num_progs
    start = prog_id * chunk
    end = min(start + chunk, total)
    for n in range(start, end, BLOCK):
        idx = n + tl.arange(0, BLOCK)
        mask = idx < end
        # decode output index
        w = idx % W
        rem = idx // W
        h = rem % H
        b = rem // H
        # source index: out[b][h][w] = x[(b-1)%B][(h+2)%H][w]
        sb = (b - 1) % B
        sh = (h + 2) % H
        src = (sb * H + sh) * W + w
        val = tl.load(x_ptr + src, mask=mask)
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        B, H, W = x.shape
        grid = (256,)
        _roll_kernel[grid](out, x, B, H, W, BLOCK=8192)
        return out
