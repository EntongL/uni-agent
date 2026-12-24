import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(x_ptr, out_ptr,
                          n_rows, K, dim,
                          BLK_K: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    offs = tl.arange(0, BLK_K)
    mask = offs < dim

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    inv_s = 1.0 / s

    # top-2 softmax probabilities via max / second-max
    max1 = tl.max(e, 0)
    arg1 = tl.argmax(e, 0)
    e_masked = tl.where(offs == arg1, float("-inf"), e)
    max2 = tl.max(e_masked, 0)

    v1 = max1 * inv_s
    v2 = max2 * inv_s

    obase = out_ptr + row * K
    tl.store(obase + 0, v1)
    tl.store(obase + 1, v2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dim = self.dim
        ndim = x.ndim
        K = x.shape[dim]
        numel = x.numel()
        x_c = x.contiguous()
        x_flat = x_c.view(-1)
        out = torch.empty((numel, 2), dtype=x.dtype, device=x.device)
        BLK_K = max(16, triton.next_power_of_2(dim))
        _softmax_topk2_kernel[(numel,)](
            x_flat, out, numel, K, dim, BLK_K=BLK_K
        )
        # reshape out back to a leading dim of length 2 at position `dim`
        shape = list(x.shape)
        shape[dim] = 2
        return out.view(shape)
