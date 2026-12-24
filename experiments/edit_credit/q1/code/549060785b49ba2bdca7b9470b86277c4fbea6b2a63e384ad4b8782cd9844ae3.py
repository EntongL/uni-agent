import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_one_hot_kernel(x_ptr, out_ptr, num_classes, x_numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < x_numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    is_nan = tl.math.isnan(x)
    # one_hot: out[flat, c] = 1 if c == is_nan(flat) else 0
    # is_nan is 0 or 1
    for c in range(0, num_classes):
        val = tl.where(is_nan == c, 1.0, 0.0)
        out_offs = offs * num_classes + c
        tl.store(out_ptr + out_offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape + (self.num_classes,), dtype=torch.float32, device=x.device)
        x_numel = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(x_numel, BLOCK),)
        _isnan_one_hot_kernel[grid](
            x, out, self.num_classes, x_numel, BLOCK=BLOCK,
        )
        return out
