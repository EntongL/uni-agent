import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, mask_ptr, in_features, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row
    cols = tl.arange(0, BLOCK)
    mask = cols < in_features
    x = tl.load(x_ptr + pid * in_features + cols, mask=mask, other=0.0)
    result = tl.maximum((x > 0).to(tl.int32), (x < 1).to(tl.int32)).to(tl.float32)
    tl.store(mask_ptr + pid * in_features + cols, result, mask=mask)


@triton.jit
def _linear_bias_kernel(mask_ptr, weight_ptr, bias_ptr, out_ptr,
                        in_features, out_features,
                        BLOCK_BATCH: tl.constexpr, BLOCK_IN: tl.constexpr,
                        BLOCK_OUT: tl.constexpr):
    pid = tl.program_id(0)
    # grid over out_features blocks
    out_cols = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_cols < out_features
    batch_rows = tl.arange(0, BLOCK_BATCH)
    # accumulate over in_features
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for in_start in range(0, in_features, BLOCK_IN):
        in_cols = in_start + tl.arange(0, BLOCK_IN)
        in_mask = in_cols < in_features
        # load mask[batch, in] -> (BLOCK_BATCH, BLOCK_IN)
        m = tl.load(mask_ptr + batch_rows[:, None] * in_features + in_cols[None, :],
                    mask=in_mask[None, :], other=0.0)
        # load weight[out, in] -> (BLOCK_OUT, BLOCK_IN)
        w = tl.load(weight_ptr + out_cols[:, None] * in_features + in_cols[None, :],
                    mask=out_mask[:, None] & in_mask[None, :], other=0.0)
        # out[batch, out] = sum_in m[batch, in] * w[out, in]
        acc += tl.sum(tl.trans(m) * w, axis=1)
    # add bias
    bias = tl.load(bias_ptr + out_cols, mask=out_mask, other=0.0)
    acc += bias
    # store out[batch, out]
    tl.store(out_ptr + batch_rows[:, None] * out_features + out_cols[None, :],
             tl.trans(acc)[None, :],
             mask=out_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        device = x.device

        mask = torch.empty((batch_size, in_features), dtype=torch.float32, device=device)
        out = torch.empty((batch_size, out_features), dtype=torch.float32, device=device)

        _logical_or_kernel[(batch_size,)](
            x, mask, in_features,
            BLOCK=triton.next_power_of_2(in_features),
        )

        BLOCK_IN = 128
        BLOCK_OUT = 64
        grid = (triton.cdiv(out_features, BLOCK_OUT),)
        _linear_bias_kernel[grid](
            mask, self.linear.weight, self.bias, out,
            in_features, out_features,
            BLOCK_BATCH=batch_size, BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
