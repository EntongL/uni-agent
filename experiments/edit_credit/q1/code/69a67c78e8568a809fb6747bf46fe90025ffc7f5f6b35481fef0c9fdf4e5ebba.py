import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(x_ptr, mean_ptr, out_ptr, B, N, BLOCK: tl.constexpr):
    # x shape: (B, N) after flatten (B, -1)
    # mean over dim 1 -> out shape (B,)
    b = tl.program_id(0)
    base = b * N
    acc = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, N, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < N
        acc += tl.sum(tl.load(x_ptr + base + offs, mask=mask, other=0.0))
    val = acc / N
    tl.store(out_ptr + b, val + tl.load(mean_ptr))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        # flatten: (B, ...) -> (B, -1)
        B = x.shape[0]
        N = x.numel() // B
        out = torch.empty((B,), dtype=x.dtype, device=x.device)
        grid = (B,)
        _flatten_mean_kernel[grid](x, self.mean, out, B, N, BLOCK=1024)
        return out
