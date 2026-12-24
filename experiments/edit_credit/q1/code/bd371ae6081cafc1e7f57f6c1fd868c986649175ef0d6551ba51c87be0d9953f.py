import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # torch.log semantics: log(0) -> -inf, log(inf) -> +inf, log(neg) -> nan
    logx = tl.log(x)
    isinf = tl.isinf(logx)
    tl.store(out_ptr + offs, isinf, mask=mask)


def _launch(x, out, N):
    BLOCK_SIZE = 256
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    _log_isinf_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        if N > 0:
            _launch(x, out, N)
        return out
