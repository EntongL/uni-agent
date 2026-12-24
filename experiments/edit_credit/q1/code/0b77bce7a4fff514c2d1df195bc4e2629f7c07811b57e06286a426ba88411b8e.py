import torch
import triton
import triton.language as tl


@triton.jit
def _isneginf_log_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    isneg = tl.isneginf(x)
    result = tl.log(isneg.to(tl.float32))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK = 256
        grid = ((N + BLOCK - 1) // BLOCK,)
        _isneginf_log_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
