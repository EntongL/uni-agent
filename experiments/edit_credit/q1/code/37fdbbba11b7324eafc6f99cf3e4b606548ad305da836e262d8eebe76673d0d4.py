import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(x_ptr, target_ptr, out_ptr, C, invN, CBS: tl.constexpr):
    pr = tl.program_id(0)
    base = pr * C
    acc = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for c in tl.range(0, C, CBS):
        cc = tl.arange(0, CBS)
        cmask = (c + cc) < C
        offs = base + c + cc
        xv = tl.load(x_ptr + offs, mask=cmask, other=0.0)
        tv = tl.load(target_ptr + offs, mask=cmask, other=0.0)
        d = tl.abs(-xv - tv)
        d = tl.where(cmask, d, 0.0)
        acc += tl.sum(d)
    z = tl.arange(0, 1)
    tl.store(out_ptr + z, acc * invN)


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
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _neg_l1_kernel[(R,)](x, target, out, C, 1.0 / N, CBS)
        return out.reshape(()).contiguous()


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    new = ModelNew(128, 128)
    print("new", new(x, target).item())
