import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    idx = block_start + offs
    m = idx < n_elements
    xv = tl.load(x_ptr + idx, mask=m)
    yv = tl.load(y_ptr + idx, mask=m)
    eqf = tl.where(xv == yv, 1.0, 0.0)
    tl.store(out_ptr + idx, eqf, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        xc = x.contiguous()
        yc = y.contiguous()
        out = torch.empty(xc.shape, dtype=torch.float32, device=xc.device)
        n = xc.numel()
        BS = 128
        _eq_clamp_kernel[(triton.cdiv(n, BS),)](xc, yc, out, n, BLOCK_SIZE=BS)
        return out
