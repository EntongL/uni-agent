import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    clamp_val,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    y = e / denom

    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        if x.dim() == 2:
            M, N = x.shape
            out = torch.empty_like(x)
            BLOCK_N = triton.next_power_of_2(N)
            _clamp_softmax_kernel[(M,)](
                x,
                out,
                M,
                N,
                self.clamp_val,
                BLOCK_N=BLOCK_N,
            )
            return out
        # Fallback for unexpected shapes: fall back to PyTorch reference.
        import torch.nn.functional as F

        xc = torch.clamp(x, min=-self.clamp_val, max=self.clamp_val)
        return F.softmax(xc, dim=self.softmax_dim)
