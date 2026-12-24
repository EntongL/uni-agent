import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(fbuf_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # fbuf_ptr: float32 view of complex64 buffer, layout [re0, im0, re1, im1, ...]
    # total float elements = 2 * n_elements
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    # element index offs; re at 2*offs, im at 2*offs+1
    re_off = 2 * offs
    im_off = re_off + 1
    rm = mask
    re = tl.load(fbuf_ptr + re_off, mask=rm)
    im = tl.load(fbuf_ptr + im_off, mask=rm)
    mag = tl.sqrt(re * re + im * im)
    res = tl.exp(mag)
    tl.store(out_ptr + offs, res, mask=rm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        # float32 view of the complex64 buffer
        fbuf = x.view(torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _abs_exp_kernel[grid](fbuf, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
