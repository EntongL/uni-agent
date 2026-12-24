import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selu_mean_kernel(
    x_ptr, out_ptr,
    out_features,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < out_features  # rows < batch

    alpha = 1.6732632423543772
    scale = 1.0507009873554805

    n = tl.arange(0, BLOCK_N)
    n_mask = n < out_features

    # load (BLOCK_M, BLOCK_N) tile of linear output
    tile = tl.load(x_ptr + rows[:, None] * out_features + n[None, :],
                   mask=row_mask[:, None] & n_mask[None, :], other=0.0)

    # selu
    y = tl.where(tile > 0, scale * tile, alpha * scale * tl.exp(tile) - alpha)
    y = tl.where(n_mask[None, :], y, 0.0)
    result = tl.sum(y, axis=1) / out_features

    tl.store(out_ptr + rows, result, mask=row_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # linear part in PyTorch (uses self.linear weights)
        linear_out = self.linear(x)  # (batch, out_features)
        batch = linear_out.shape[0]
        out = torch.empty(batch, device=x.device, dtype=torch.float32)

        BLOCK_M = 32
        BLOCK_N = 256
        grid = ((batch + BLOCK_M - 1) // BLOCK_M,)
        _selu_mean_kernel[grid](
            linear_out, out,
            self.out_features,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
