import torch
import triton
import triton.language as tl


@triton.jit
def _clip_cumsum_kernel(x_ptr, out_ptr, n, clip_min, BLOCK: tl.constexpr):
    # 1D cumsum along dim 0: each program handles a contiguous tile.
    # Use a single program per whole vector (n is small in this op).
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = tl.maximum(x, clip_min)
    cs = tl.cumsum(x, axis=0)
    tl.store(out_ptr + offs, cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, clip_min, cumsum_dim):
        super(ModelNew, self).__init__()
        self.clip_min = clip_min
        self.cumsum_dim = cumsum_dim

    def forward(self, x):
        x = x.contiguous()
        if self.cumsum_dim == 0 and x.dim() == 1:
            n = x.numel()
            BLOCK = max(16, triton.next_power_of_2(n))
            out = torch.empty_like(x)
            _clip_cumsum_kernel[(1,)](
                x, out, n, self.clip_min, BLOCK=BLOCK
            )
            return out
        # Fallback for other dims/shapes: compute in PyTorch-free path via triton
        # For general case, reshape to 2D (rows, cols) with cumsum along last.
        if x.dim() == 1:
            # cumsum along the only dim, but handled above; still handle dim!=0
            n = x.numel()
            BLOCK = max(16, triton.next_power_of_2(n))
            out = torch.empty_like(x)
            _clip_cumsum_kernel[(1,)](
                x, out, n, self.clip_min, BLOCK=BLOCK
            )
            return out
        # Generic: flatten leading dims, cumsum along cumsum_dim
        # Move cumsum_dim to last, reshape to 2D
        perm = list(range(x.dim()))
        perm[self.cumsum_dim], perm[-1] = perm[-1], perm[self.cumsum_dim]
        y = x.permute(perm).contiguous()
        shape = y.shape
        cols = shape[-1]
        rows = y.numel() // cols
        out2 = torch.empty_like(y)
        BLOCK = max(16, triton.next_power_of_2(cols))
        _clip_cumsum_kernel[(rows,)](
            y, out2, cols, self.clip_min, BLOCK=BLOCK
        )
        inv = list(range(x.dim()))
        inv[self.cumsum_dim], inv[-1] = inv[-1], inv[self.cumsum_dim]
        out2 = out2.permute(inv)
        return out2.reshape(x.shape)
