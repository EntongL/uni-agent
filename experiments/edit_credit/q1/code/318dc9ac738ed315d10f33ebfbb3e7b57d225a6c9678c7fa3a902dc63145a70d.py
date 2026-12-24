import torch
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    count = tl.sum(tl.where(x != 0, 1, 0).to(tl.int32))
    tl.atomic_add(Out, count)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.zeros(1, dtype=torch.int32, device=x.device)
        block = 1024
        grid = (triton.cdiv(n, block),)
        _relu_count_nonzero_kernel[grid](x, out, n, BLOCK=block)
        return out[0]
