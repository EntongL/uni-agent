import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, cond,
                       B, H, W, s0, s1,
                       BLOCK: tl.constexpr):
    # 256 fixed programs, each loops over contiguous W tiles.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for t in range(pid, B * H * (W // BLOCK), nprog):
        ob = t // (H * (W // BLOCK))
        rem = t % (H * (W // BLOCK))
        oh = rem // (W // BLOCK)
        owb = rem % (W // BLOCK)

        # source indices for torch.roll(x, shifts=(s0, s1), dims=(0, 1))
        sb = (ob - s0) % B
        sh = (oh - s1) % H

        base = (sb * H + sh) * W + owb * BLOCK
        offs = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + base + offs)
        # max(x, cond) == torch.where(x > cond, x, cond); use tl.maximum to
        # avoid the NPU Triton ternary (tl.where) miscompile for x > cond.
        x = tl.maximum(x, cond)
        tl.store(out_ptr + t * BLOCK + offs, x)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        cond = self.condition_tensor.item()
        s0, s1 = self.shift
        BLOCK = 128
        grid = (256,)
        _where_roll_kernel[grid](x, out, cond, B, H, W, s0, s1, BLOCK=BLOCK)
        return out
