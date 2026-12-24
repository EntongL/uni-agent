import torch
import triton
import triton.language as tl


@triton.jit
def _triu_roll_kernel(x_ptr, out_ptr, n, stride, diagonal,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    col = idx % n
    src = (col - stride) % n
    val = tl.load(x_ptr + src, mask=mask, other=0.0)
    keep = src >= col + diagonal
    out = tl.where(keep, val, 0.0)
    tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, stride, diagonal):
        super().__init__()
        self.stride = stride
        self.diagonal = diagonal

    def forward(self, x):
        shape = x.shape
        n = shape[-1]
        flat = x.reshape(-1)
        out = torch.empty_like(flat)
        total = flat.numel()
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _triu_roll_kernel[grid](
            flat, out, n, self.stride, self.diagonal, BLOCK=BLOCK,
        )
        return [out.reshape(shape)]
