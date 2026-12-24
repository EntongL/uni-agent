import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr,
    out_ptr,
    running_mean,
    running_var,
    weight,
    bias,
    hw,
    num_channels,
    N: tl.constexpr,
):
    c = tl.program_id(0)
    # running stats are shape (num_channels,) for this channel
    mean = tl.load(running_mean + c)
    var = tl.load(running_var + c)
    w = tl.load(weight + c)
    b = tl.load(bias + c)
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    # base offset for this channel: channel c starts at c * hw
    base = c * hw
    offs = tl.arange(0, N)
    for start in range(0, hw, N):
        idx = start + offs
        mask = idx < hw
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + base + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        out = torch.empty(
            (x1.shape[0], self.num_features1 + self.num_features2, x1.shape[2], x1.shape[3]),
            device=x1.device,
            dtype=x1.dtype,
        )
        N = 1024
        # batch norm 1 into out[:, :f1]
        _bn_normalize_kernel[(self.num_features1,)](
            x1, out,
            self.bn1.running_mean, self.bn1.running_var,
            self.bn1.weight, self.bn1.bias,
            x1.shape[2] * x1.shape[3],
            self.num_features1,
            N=N,
        )
        # batch norm 2 into out[:, f1:]
        out2 = out[:, self.num_features1:]
        _bn_normalize_kernel[(self.num_features2,)](
            x2, out2,
            self.bn2.running_mean, self.bn2.running_var,
            self.bn2.weight, self.bn2.bias,
            x2.shape[2] * x2.shape[3],
            self.num_features2,
            N=N,
        )
        return out
