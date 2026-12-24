import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    # IEEE infinity test via sign flip:  isinf(v) <=> sign(v) != sign(-v).
    #   +/-inf -> True ;  finite (incl. +0/-0) -> False ;  nan -> False.
    xpos = x > 0.0
    xneg = x < 0.0
    npos = (-x) > 0.0
    nneg = (-x) < 0.0
    res = (xpos & nneg) | (xneg & npos)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
