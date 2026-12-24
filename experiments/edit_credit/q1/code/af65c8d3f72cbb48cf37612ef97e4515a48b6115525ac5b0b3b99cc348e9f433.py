import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, B, H, W, s0, s1, BLOCK: tl.constexpr):
    # out[b, h, w] = x[(b - shift0) % B, (h - shift1) % H, w]
    # s0 = (-shift0) % B, s1 = (-shift1) % H, both NON-NEGATIVE, computed in
    # Python (floor-mod). Then sb = (b + s0) % B, sh = (h + s1) % H with
    # always non-negative operands, so the backend modulo is correct even if
    # it uses C-style truncation.
    b = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.arange(0, BLOCK)
    sb = (b + s0) % B
    sh = (h + s1) % H
    vals = tl.load(x_ptr + (sb * H + sh) * W + w)
    tl.store(out_ptr + (b * H + h) * W + w, vals)


def _as_int(v):
    if isinstance(v, torch.Tensor):
        return int(v.item())
    return int(v)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        if isinstance(shift, (list, tuple)) and len(shift) == 1 and isinstance(shift[0], (list, tuple)):
            shift = shift[0]
        self.shift = tuple(_as_int(v) for v in shift)

    def forward(self, x, shift=None):
        if shift is None:
            shift = self.shift
        x = torch.nn.Identity()(x)
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        shift0 = _as_int(shift[0])
        shift1 = _as_int(shift[1])
        s0 = (-shift0) % B
        s1 = (-shift1) % H
        BLOCK = triton.next_power_of_2(W)
        _roll_kernel[(B, H)](x, out, B, H, W, s0, s1, BLOCK=BLOCK)
        return out
