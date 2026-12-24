import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, in_features, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    out1 = tl.where((x > 0) & (y < in_features), 1.0, 0.0)
    out2 = x * x + y * y
    tl.store(out1_ptr + offs, out1, mask=mask)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty_like(x)
        out2 = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(numel, BLOCK),)
        _pow_logical_and_kernel[grid](
            x, y, out1, out2, self.in_features, numel, BLOCK=BLOCK,
        )
        return out1, out2
