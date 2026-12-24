import torch
import triton
import triton.language as tl


@triton.jit
def _log2_rem_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < n
    xv = tl.load(x_ptr + off, mask=mask)
    # Faithful float64 evaluation of reference: remainder(log2(x), 2).
    ld = tl.math.log2(xv.to(tl.float64))
    r = ld - 2.0 * tl.floor(ld / 2.0)
    tl.store(out_ptr + off, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_f = x.reshape(-1).contiguous()
        n = x_f.numel()
        out = torch.empty(n, dtype=torch.float64, device=x_f.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _log2_rem_kernel[grid](x_f, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape).to(orig_dtype)
