import torch
import triton
import triton.language as tl


@triton.jit
def _pow_logical_and_kernel(
    x_ptr,
    y_ptr,
    out1_ptr,
    out2_ptr,
    in_features,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    out1 = ((x > 0) & (y < in_features)).to(tl.float32)
    out2 = x * x + y * y

    tl.store(out1_ptr + offsets, out1, mask=mask)
    tl.store(out2_ptr + offsets, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty_like(x, dtype=torch.float32)
        out2 = torch.empty_like(x, dtype=torch.float32)
        numel = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _pow_logical_and_kernel[grid](
            x, y, out1, out2, self.in_features, numel, BLOCK_SIZE=BLOCK_SIZE
        )
        return out1, out2
