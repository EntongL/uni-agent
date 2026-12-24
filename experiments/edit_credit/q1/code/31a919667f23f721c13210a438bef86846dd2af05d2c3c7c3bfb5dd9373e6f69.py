import torch
import triton
import triton.language as tl


@triton.jit
def _pow_and_kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, in_features,
                     numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)

    cond = tl.logical_and(x > 0, y < in_features)
    out1 = cond.to(tl.float32)

    out2 = x * x + y * y

    tl.store(out1_ptr + offs, out1, mask=mask)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        out1 = torch.empty_like(x, dtype=torch.float32)
        out2 = torch.empty_like(x, dtype=torch.float32)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _pow_and_kernel[grid](x, y, out1, out2, self.in_features, numel,
                              BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
