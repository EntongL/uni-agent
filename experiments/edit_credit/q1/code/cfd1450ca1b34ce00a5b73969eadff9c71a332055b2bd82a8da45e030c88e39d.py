import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(x_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    """Row-parallel softmax (dim=1) followed by clamp(min=0.0).

    x is contiguous [M, D]; out is contiguous [M, D].
    Each program handles one row.  Numerically stable softmax using
    tl.max / tl.exp / tl.sum (portable; no device-only intrinsics).
    """
    row = tl.program_id(0)
    base = row * D
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf")).to(tl.float32)

    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    p = tl.maximum(p, 0.0)  # clamp(min=0.0, max=None)

    tl.store(out_ptr + base + offs, p.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        M, D = x.shape
        p = torch.empty_like(x)
        BLOCK_D = triton.next_power_of_2(D)
        _softmax_clamp_kernel[(M,)](x, p, D, BLOCK_D=BLOCK_D)
        return self.fc(p)
