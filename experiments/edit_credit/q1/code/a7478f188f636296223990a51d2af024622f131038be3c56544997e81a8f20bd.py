import torch
import triton
import triton.language as tl


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # log(0) -> -inf and log(inf) -> +inf are the only isinf(log(x)) cases.
    # Detect inf input without relying on tl.isinf: IEEE inf*0 == NaN, else finite*0 == 0.
    logx = tl.log(x)
    zero = tl.zeros_like(logx)
    # inf iff (v * 0) != v * 0  (NaN self-inequality); finite*0==0 so finite never triggers.
    isinf = (logx * zero) != (logx * zero)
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
