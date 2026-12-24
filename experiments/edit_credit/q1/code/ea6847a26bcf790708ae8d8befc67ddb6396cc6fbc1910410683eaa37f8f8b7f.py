import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _level3_matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                               batch_size, in_features, out_features,
                               BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # Each program handles one batch row: compute full row of x @ W, then min
    row = tl.program_id(0)
    # Load x row: [in_features]
    in_off = tl.arange(0, BLOCK_IN)
    x_row = tl.load(x_ptr + row * in_features + in_off)  # [BLOCK_IN]

    # Compute y = x_row @ W  -> [out_features]
    # W is [in_features, out_features]
    acc = tl.zeros((BLOCK_OUT,), dtype=x_row.dtype)
    for out_start in range(0, out_features, BLOCK_OUT):
        out_off = out_start + tl.arange(0, BLOCK_OUT)
        w_tile = tl.load(w_ptr + in_off[:, None] * out_features + out_off[None, :])
        acc += tl.sum(x_row[:, None] * w_tile, axis=0)

    # Take min over the out_features dimension
    result = tl.min(acc, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _level3_matmul_min_kernel[(x.shape[0],)](
            x, self.weight, out,
            x.shape[0], self._in_features, self._out_features,
            BLOCK_IN=64, BLOCK_OUT=32,
        )
        return out
