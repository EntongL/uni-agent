import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                        batch_size, in_features, out_features,
                        BM: tl.constexpr, BN: tl.constexpr):
    # each program handles one batch row
    row = tl.program_id(0)
    # load x row: [in_features]
    x = tl.load(x_ptr + row * in_features + tl.arange(0, BN))
    # compute matmul row: x @ w -> [out_features]
    # w is [in_features, out_features]
    result = tl.zeros((BN,), dtype=x.dtype)
    for i in range(0, in_features, BM):
        w_tile = tl.load(w_ptr + (i + tl.arange(0, BM)) * out_features
                         + tl.arange(0, BN))
        # x_tile: [BM], w_tile: [BM, BN]
        x_tile = tl.load(x_ptr + row * in_features + i + tl.arange(0, BM))
        result += tl.sum(x_tile[:, None] * w_tile, axis=0)
    # min over out_features dim
    min_val = tl.min(result, axis=0)
    tl.store(out_ptr + row, min_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        _matmul_min_kernel[(x.shape[0],)](
            x, self.weight, out,
            x.shape[0], self.in_features, self.out_features,
            BM=64, BN=32,
        )
        return out
