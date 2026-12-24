import torch
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    cnt = tl.sum(tl.where(r != 0.0, 1, 0).to(tl.int32))
    tl.store(out_ptr, cnt)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        numel = x.numel()
        out = torch.empty((), dtype=torch.int32, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _relu_count_nonzero_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out.to(torch.int64)
