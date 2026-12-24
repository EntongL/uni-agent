import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_reduce_kernel(x_ptr, target_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    t = tl.load(target_ptr + offs, mask=mask, other=0.0)
    d = tl.abs(tl.neg(x) - t)
    tl.store(out_ptr + pid, tl.sum(d, axis=0))


@triton.jit
def _final_sum_kernel(part_ptr, out_ptr, NPG, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NPG
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr, tl.sum(v, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        N = x.numel()
        BLOCK_SIZE = 1024
        npg = triton.cdiv(N, BLOCK_SIZE)
        part = torch.empty(npg, device=x.device, dtype=torch.float32)
        _neg_l1_reduce_kernel[(npg,)](x, target, part, N, BLOCK_SIZE)
        scalar = torch.empty(1, device=x.device, dtype=torch.float32)
        SB = triton.next_power_of_2(max(1, npg))
        _final_sum_kernel[(1,)](part, scalar, npg, SB)
        loss = scalar / N
        return loss


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    new = ModelNew(128, 128)
    print("new", new(x, target).item())
