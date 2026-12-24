import torch
import triton
import triton.language as tl


# torch.fmod(a, b) = a - trunc(a / b) * b  (truncation toward zero, sign of a).
# This Ascend/Triton build exposes no tl.fmod and rejects fp32 `//`, so the
# quotient is built from tl.floor / tl.ceil (proven available) selected by sign:
#   trunc(q) = q >= 0 ? floor(q) : ceil(q).
# torch.log2(x) == tl.log2(x) bit-exactly for positive fp32 x, so the pipeline
# matches torch.log2(x) then torch.fmod(lx, 2).
@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    lx = tl.log2(x)
    q = lx / 2.0
    neg = (q < 0.0)
    tf = tl.where(neg, tl.ceil(q), tl.floor(q))
    r = lx - tf * 2.0
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
