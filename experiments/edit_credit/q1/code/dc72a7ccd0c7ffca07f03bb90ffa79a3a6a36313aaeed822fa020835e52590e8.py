import torch
import triton
import triton.language as tl


@triton.jit
def _kern_expm1_elementwise_candidate_final(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    valid = idx < n
    vals = tl.load(x_ptr + idx, mask=valid, other=0.0)
    res = tl.exp(vals) - 1.0
    tl.store(out_ptr + idx, res, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        src = x.contiguous()
        total = src.numel()
        dst = torch.empty_like(src)
        block = 256
        grid = (triton.cdiv(total, block),)
        _kern_expm1_elementwise_candidate_final[grid](src, dst, total, BLOCK=block)
        return dst
