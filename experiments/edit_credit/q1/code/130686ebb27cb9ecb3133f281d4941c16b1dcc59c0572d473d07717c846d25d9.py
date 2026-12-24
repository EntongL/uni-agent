import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, target_ptr, out_ptr, R, C, invN, RBS: tl.constexpr, CBS: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    rows = pr * RBS + tl.arange(0, RBS)[:, None]
    cols = pc * CBS + tl.arange(0, CBS)[None, :]
    mask = (rows < R) & (cols < C)
    x = tl.load(x_ptr + rows * C + cols, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(target_ptr + rows * C + cols, mask=mask, other=0.0).to(tl.float32)
    d = tl.abs(-x - t)
    d = tl.where(mask, d, 0.0)
    part = tl.sum(d) * invN
    tl.store(out_ptr + pr * tl.num_programs(1) + pc, part)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        R, C = x.shape
        N = R * C
        CBS = 64
        RBS = 8
        npr = R // RBS
        npc = C // CBS
        out = torch.empty((npr, npc), device=x.device, dtype=x.dtype)
        _neg_l1_kernel[(npr, npc)](x, target, out, R, C, 1.0 / N, RBS, CBS)
        return out.sum().reshape(()).contiguous()


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    new = ModelNew(128, 128)
    print("new", new(x, target).item())
