import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, in_features, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    cond = tl.logical_and(x > 0, y < in_features).to(tl.float32)
    tl.store(out1_ptr + offs, cond, mask=mask)
    result = tl.pow(x, 2) + tl.pow(y, 2)
    tl.store(out2_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out1 = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        out2 = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _kernel[grid](x, y, out1, out2, self.in_features, N, BLOCK=BLOCK)
        return out1, out2
