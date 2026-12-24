import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(x_ptr, weight_ptr, bias_ptr, running_mean_ptr,
                    running_var_ptr, other_ptr, out_ptr,
                    num_features, height, width, total_elements,
                    BLOCK: tl.constexpr):
    # Each program handles a chunk of the flattened output.
    # Grid: fixed 256 programs, loop with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for chunk in range(pid, total_elements, num_progs * BLOCK):
        idx = chunk + tl.arange(0, BLOCK)
        mask = idx < total_elements

        # Compute batch and channel from flat index
        # Layout: (batch, channel, height, width)
        hw = height * width
        bc = idx // hw
        spatial = idx % hw
        b = bc // num_features
        c = bc % num_features

        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)

        # Load running stats for this channel
        rm = tl.load(running_mean_ptr + c, mask=mask, other=0.0)
        rv = tl.load(running_var_ptr + c, mask=mask, other=1.0)
        w = tl.load(weight_ptr + c, mask=mask, other=1.0)
        bias = tl.load(bias_ptr + c, mask=mask, other=0.0)

        # Eval mode: normalize using running stats
        eps = 1e-5
        inv_std = 1.0 / tl.sqrt(rv + eps)
        normed = (vals - rm) * inv_std * w + bias

        # Convert to int and XOR
        normed_int = normed.to(tl.int32)
        other_val = tl.load(other_ptr + idx, mask=mask, other=0.0).to(tl.int32)
        result = (normed_int ^ other_val).to(tl.float32)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self.num_features = num_features
        self.other_shape = other_shape

    def forward(self, x):
        x = x.contiguous()
        other = self.other.contiguous()
        batch_size, num_features, height, width = x.shape
        total_elements = batch_size * num_features * height * width

        out = torch.empty_like(x)

        BLOCK = 1024
        grid = (256,)

        _bn_xor_kernel[grid](
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            other, out,
            num_features, height, width, total_elements,
            BLOCK=BLOCK,
        )
        return out
