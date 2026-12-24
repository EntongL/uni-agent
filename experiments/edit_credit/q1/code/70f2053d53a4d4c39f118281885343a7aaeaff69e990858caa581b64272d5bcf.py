import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    x_ptr, other_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr,
    out_ptr,
    batch_size, channels, hw, num_channels,
    eps, momentum,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid
    # per-channel reduction over the batch*hw elements for channel c
    base = c * hw
    # x layout: [N, C, H, W] -> element (n, c, hw) at n*C*hw + c*hw + hw_idx
    stride_n = channels * hw
    # accumulate sum and sum of squares over all n and hw
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for n in range(0, batch_size):
        row_base = n * stride_n + base
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            total += tl.sum(vals)
            total_sq += tl.sum(vals * vals)
    count = batch_size * hw
    mean = total / count
    var = total_sq / count - mean * mean
    # update running stats (momentum default 0.1)
    new_rm = (1.0 - momentum) * tl.load(running_mean_ptr + c) + momentum * mean
    new_rv = (1.0 - momentum) * tl.load(running_var_ptr + c) + momentum * var
    tl.store(running_mean_ptr + c, new_rm)
    tl.store(running_var_ptr + c, new_rv)
    # normalization params
    inv_std = 1.0 / tl.sqrt(var + eps)
    gamma = tl.load(weight_ptr + c)
    beta = tl.load(bias_ptr + c)
    scale = gamma * inv_std
    shift = beta - mean * scale
    # write normalized channel
    for n in range(0, batch_size):
        row_base = n * stride_n + base
        for h in range(0, hw, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < hw
            vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
            normed = vals * scale + shift
            normed_int = normed.to(tl.int32)
            other_int = tl.load(other_ptr + row_base + offs, mask=mask, other=0).to(tl.int32)
            xored = normed_int ^ other_int
            result = xored.to(tl.float32)
            tl.store(out_ptr + row_base + offs, result, mask=mask)


def _make_bn_state(num_features, device):
    return {
        'weight': torch.ones(num_features, device=device),
        'bias': torch.zeros(num_features, device=device),
        'running_mean': torch.zeros(num_features, device=device),
        'running_var': torch.ones(num_features, device=device),
        'num_batches_tracked': torch.zeros(1, dtype=torch.long, device=device),
    }


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = other_shape
        self._other = None
        self._bn_state = None

    def _ensure_state(self, x):
        device = x.device
        if self._other is None:
            self._other = torch.randn(self.other_shape, device=device)
        if self._bn_state is None:
            self._bn_state = _make_bn_state(self.num_features, device)
        return self._other, self._bn_state

    def forward(self, x):
        other, bn = self._ensure_state(x)
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty_like(x)
        eps = 1e-5
        momentum = 0.1
        grid = (channels,)
        _bn_xor_kernel[grid](
            x, other, bn['weight'], bn['bias'],
            bn['running_mean'], bn['running_var'],
            out,
            batch_size, channels, hw, channels,
            eps, momentum,
            BLOCK=256,
        )
        return out
