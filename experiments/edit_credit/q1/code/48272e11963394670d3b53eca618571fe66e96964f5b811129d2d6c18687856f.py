import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_last_dim_kernel(X, Out,
                          K: tl.constexpr,
                          W: tl.constexpr):
    row_idx = tl.program_id(0)
    offs_w = tl.arange(0, W)
    x = tl.load(X + row_idx * W + offs_w)

    for k in tl.range(0, K):
        m = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0)
        tl.store(Out + row_idx * K + k, m)
        mask = (offs_w == idx)
        x = tl.where(mask, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_squeezed = torch.squeeze(x, dim=self.dim)
        shape = x_squeezed.shape
        W = shape[-1]
        num_rows = 1
        for d in shape[:-1]:
            num_rows *= d

        x_flat = x_squeezed.contiguous().view(num_rows, W)
        out = torch.empty((num_rows, self.k), device=x.device, dtype=x.dtype)

        _topk_last_dim_kernel[(num_rows,)](x_flat, out, K=self.k, W=W)

        out_shape = shape[:-1] + (self.k,)
        return out.view(out_shape)
