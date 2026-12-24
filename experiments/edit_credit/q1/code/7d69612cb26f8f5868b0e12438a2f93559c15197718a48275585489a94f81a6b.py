import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(XF, OUT, total2, BLOCK_SIZE: tl.constexpr):
    # XF is the complex64 tensor reinterpreted as float32 with 2*N lanes:
    # lane 2*e holds real of element e, lane 2*e+1 holds imag of element e.
    # OUT is float32 with N lanes. total2 = 2*N.
    pid = tl.program_id(0)
    offs2 = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask2 = offs2 < total2
    e = offs2 // 2
    is_re = (offs2 % 2) == 0
    re = tl.load(XF + 2 * e, mask=mask2, other=0.0)
    im = tl.load(XF + 2 * e + 1, mask=mask2, other=0.0)
    store_mask = mask2 & is_re
    mod = tl.sqrt(re * re + im * im)
    val = tl.exp(mod)
    tl.store(OUT + e, val, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1)
        n = x2.numel()
        out = torch.empty((n,), dtype=torch.float32, device=x.device)
        if n == 0:
            return out.reshape(orig_shape)
        xf = x2.view(torch.float32)  # 2*N float32 lanes, same storage
        total2 = 2 * n
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total2, BLOCK_SIZE),)
        _abs_exp_kernel[grid](xf, out, total2, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
