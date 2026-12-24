import torch
import triton
import triton.language as tl


@triton.jit
def _masked_fill_argmax_kernel(x_ptr, mask_ptr, out_ptr, N, mask_value, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask_offs = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask_offs, other=float('-inf'))
    m = tl.load(mask_ptr + row * N + offs, mask=mask_offs, other=False)
    x = tl.where(m, tl.full([BLOCK], mask_value, dtype=x.dtype), x)
    val = tl.max(x)
    idx = tl.argmax(x, axis=0)
    tl.store(out_ptr + row, idx)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super(ModelNew, self).__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x, mask):
        x = x.contiguous()
        mask = mask.contiguous()
        if self.dim == -1:
            dim = x.dim() - 1
        else:
            dim = self.dim
        N = x.shape[dim]
        out_shape = list(x.shape)
        del out_shape[dim]
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        rows = out.numel()
        BLOCK = triton.next_power_of_2(N)
        _masked_fill_argmax_kernel[(rows,)](
            x, mask, out, N, self.mask_value, dim, BLOCK=BLOCK
        )
        return out
