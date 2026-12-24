import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_tan_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    xv = tl.load(x_ptr + offsets, mask=mask)
    yv = tl.load(y_ptr + offsets, mask=mask)
    # logical_or on bool tensors: bitwise OR of the 0/1 values
    lor = xv | yv
    # tan(bool) == tan(0.0 or 1.0); compute in float32 as sin/cos
    v = lor.to(tl.float32)
    res = tl.sin(v) / tl.cos(v)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _logical_or_tan_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
