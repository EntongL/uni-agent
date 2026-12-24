import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, y_ptr, out_ptr, out2_ptr, in_features, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    cond = tl.logical_and(x > 0, y < in_features)
    out = cond.to(tl.float32)
    out2 = x * x + y * y
    tl.store(out_ptr + offs, out, mask=mask)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x)
        out2 = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _fused_kernel[grid](x, y, out, out2, self.in_features, N, BLOCK_SIZE=BLOCK_SIZE)
        return out, out2
