import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_logsumexp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    num_inputs, num_hidden,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for h0 in range(0, num_hidden, BLOCK_N):
        cols = h0 + tl.arange(0, BLOCK_N)
        mask_n = cols < num_hidden
        y = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for i0 in range(0, num_inputs, BLOCK_M):
            i_cols = i0 + tl.arange(0, BLOCK_M)
            mask_m = i_cols < num_inputs
            x_tile = tl.load(x_ptr + row * num_inputs + i_cols,
                             mask=mask_m, other=0.0)
            w_tile = tl.load(w_ptr + cols[:, None] * num_inputs + i_cols[None, :],
                             mask=mask_n[:, None] & mask_m[None, :], other=0.0)
            y += tl.sum(w_tile * x_tile[None, :], axis=1)
        bias = tl.load(b_ptr + cols, mask=mask_n, other=0.0)
        y = tl.maximum(y + bias, 0.0)
        acc += tl.where(mask_n, y, 0.0)
    m = tl.max(acc)
    lse = m + tl.log(tl.sum(tl.exp(acc - m)))
    tl.store(out_ptr + row, lse)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, num_hidden: int):
        super().__init__()
        self.num_inputs = num_inputs
        self.num_hidden = num_hidden
        self.w = torch.randn(num_hidden, num_inputs) * (num_inputs ** -0.5)
        self.b = torch.zeros(num_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w.to(x.device)
        b = self.b.to(x.device)
        out = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
        grid = (x.shape[0],)
        _linear_relu_logsumexp_kernel[grid](
            x, w, b, out,
            self.num_inputs, self.num_hidden,
            BLOCK_M=32, BLOCK_N=64,
        )
        return out
