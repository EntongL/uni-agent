import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_l1_total_kernel(x_ptr, target_ptr, out_ptr, R, C, invN, CBS: tl.constexpr):
    offs = tl.arange(0, CBS)
    acc = tl.zeros((CBS,), dtype=x_ptr.dtype.element_ty)
    for r in tl.range(0, R):
        m = offs < C
        xv = tl.load(x_ptr + r * C + offs, mask=m, other=0.0).to(tl.float32)
        tv = tl.load(target_ptr + r * C + offs, mask=m, other=0.0).to(tl.float32)
        d = tl.abs(-xv - tv)
        d = tl.where(m, d, 0.0)
        acc += d
    res = tl.sum(acc) * invN
    tl.store(out_ptr, res.to(tl.bfloat16))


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
        _neg_l1_total_kernel[(1,)](x, target, out, R, C, 1.0 / N, CBS)
        return out.reshape(()).contiguous()


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    new = ModelNew(128, 128)
    print("new", new(x, target).item())
