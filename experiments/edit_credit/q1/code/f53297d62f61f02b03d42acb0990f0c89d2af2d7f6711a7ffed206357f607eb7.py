import torch
import triton
import triton.language as tl


@triton.jit
def _all_kernel(x_ptr, out_ptr, R, D, BLOCK: tl.constexpr):
    d = tl.program_id(0)
    if d < D:
        base = d * R
        acc = tl.full([BLOCK], 1, dtype=tl.int32)
        for i in range(0, R, BLOCK):
            offs = base + i + tl.arange(0, BLOCK)
            mask = tl.arange(0, BLOCK) < (R - i)
            v = tl.load(x_ptr + offs, mask=mask, other=1)
            acc = acc & (v != 0).to(tl.int32)
        # all-true iff every element was nonzero
        tl.store(out_ptr + d, (tl.min(acc) == 1).to(tl.int8))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        if self.reduction_dim == 0:
            B, D = x.shape
            R = B * self.repeat_interleave_amount
            out = torch.empty(D, device=x.device, dtype=torch.int8)
            _all_kernel[(D,)](x, out, R, D, BLOCK=128)
            return out.to(torch.bool)
        else:
            B, D = x.shape
            R = D * self.repeat_interleave_amount
            out = torch.empty(B, device=x.device, dtype=torch.int8)
            _all_kernel[(B,)](x, out, R, B, BLOCK=128)
            return out.to(torch.bool)
