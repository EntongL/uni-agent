import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, target_ptr, out_ptr, N, invN, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = npg * BLOCK_SIZE
    local = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, N, stride):
        offs = i + pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        t = tl.load(target_ptr + offs, mask=mask, other=0.0)
        local += tl.abs(-x - t)
    s = tl.sum(local, axis=0) * invN
    tl.atomic_add(out_ptr, s)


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
        grid = (256, 1, 1)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _neg_l1_kernel[grid](x, target, out, N, 1.0 / N, BLOCK_SIZE)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    new = ModelNew(128, 128)
    print("new", new(x, target).item())
