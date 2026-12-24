import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_selu_mean_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
):
    row = tl.program_id(0)

    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946

    total_sum = 0.0

    for out_start in range(0, out_features, 32):
        out_idx = out_start + tl.arange(0, 32)
        out_mask = out_idx < out_features

        bias = tl.load(b_ptr + out_idx, mask=out_mask, other=0.0)

        acc = tl.zeros((32,), dtype=tl.float32)
        for k_start in range(0, in_features, 32):
            k_idx = k_start + tl.arange(0, 32)
            k_mask = k_idx < in_features
            x_vals = tl.load(
                x_ptr + row * in_features + k_idx,
                mask=k_mask,
                other=0.0,
            )
            w_vals = tl.load(
                w_ptr + out_idx[:, None] * in_features + k_idx[None, :],
                mask=out_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(x_vals[None, :] * w_vals, axis=1)

        acc += bias

        neg_mask = acc < 0
        selu_neg = scale * (alpha * tl.exp(acc) - 1.0)
        selu_pos = scale * acc
        result = tl.where(neg_mask, selu_neg, selu_pos)

        total_sum += tl.sum(result, axis=0)

    row_mean = total_sum / out_features
    tl.store(out_ptr + row, row_mean)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        # Initialize same as nn.Linear
        import math
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1 / math.sqrt(in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        weight = self.weight
        bias = self.bias
        batch_size = x.shape[0]
        out_features = self.out_features
        in_features = self.in_features

        out = torch.empty(batch_size, dtype=torch.float32, device=x.device)

        grid = (batch_size,)

        _linear_selu_mean_kernel[grid](
            x, weight, bias, out,
            in_features, out_features,
        )
        return out
