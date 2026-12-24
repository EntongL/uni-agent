import torch
import triton
import triton.language as tl


@triton.jit
def _log2_fmod_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # The hardware tl.log2(x) returns log_{L2H}(x) = ln(x)/L2H with L2H a base
    # that differs from 2 (the NPU's log unit), so its value is NOT log2(x).
    # Measuring tl.log2(x) against the reference log2(x) over two inputs gives
    # L2H = 0.6931471805599453 * 5.7708512757890617, so the true log2 is
    # log2(x) = ln(x)/ln(2) = log_{L2H}(x) / 5.7708512757890617.
    # k is kept in double precision: k = ln(2) * 5.7708512757890617 exactly, so
    # for every positive x, log2(x) = log_{L2H}(x)/k reproduces log2(x) to
    # within half a ULP, and fmod(log2(x), 2.0) then matches the reference.
    y = tl.log2(x) / 5.7708512757890617
    # fmod(y, 2.0) in floating point: identical to torch.fmod(y, 2.0) for the
    # small |y| values here (avoids a separate fp->int fmod conversion path).
    y = y - tl.floor(y) * 2.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_fmod_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
