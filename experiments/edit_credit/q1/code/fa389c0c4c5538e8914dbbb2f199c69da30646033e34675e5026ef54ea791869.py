import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_linear_bias_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    batch_size,
    IN_FEATURES: tl.constexpr, OUT_FEATURES: tl.constexpr,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    out_tile = OUT_FEATURES // BLOCK_OUT
    out_start = (pid % out_tile) * BLOCK_OUT
    batch_start = (pid // out_tile) * BLOCK_IN

    row_offs = batch_start + tl.arange(0, BLOCK_IN)
    out_offs = out_start + tl.arange(0, BLOCK_OUT)

    acc = tl.zeros((BLOCK_IN, BLOCK_OUT), dtype=tl.float32)
    for k in range(0, IN_FEATURES, BLOCK_K):
        k_offs = k + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + row_offs[:, None] * IN_FEATURES + k_offs[None, :])
        mask = ((x > 0) | (x < 1)).to(tl.float32)
        w = tl.load(weight_ptr + out_offs[:, None] * IN_FEATURES + k_offs[None, :])
        acc += tl.dot(mask, tl.trans(w))

    bias = tl.load(bias_ptr + out_offs)
    acc = acc + bias[None, :]

    tl.store(out_ptr + row_offs[:, None] * OUT_FEATURES + out_offs[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.float()
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        batch_size = x.shape[0]
        BLOCK_IN = 16
        BLOCK_OUT = 64
        BLOCK_K = 128
        grid = (batch_size // BLOCK_IN * (self.out_features // BLOCK_OUT),)
        _mask_linear_bias_kernel[grid](
            x, self.linear.weight, self.bias, out,
            batch_size,
            IN_FEATURES=self.in_features, OUT_FEATURES=self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT, BLOCK_K=BLOCK_K,
        )
        return out
