import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_dim1_kernel(Y_ptr, out_ptr, M, C, N, BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    b = tl.program_id(1)
    base = Y_ptr + (b * C + c) * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, tl.cdiv(N, BLOCK_SIZE)):
        cur = i * BLOCK_SIZE + offs
        cur_mask = cur < N
        v = tl.load(base + cur, mask=cur_mask, other=0.0)
        acc += v
    out = tl.prod(acc)
    tl.store(out_ptr + b * C + c, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )
        self._eps = eps
        self._num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batchnorm2d
        training = bn.training
        x2 = x.contiguous()
        N, C, H, W = x2.shape
        M = N * H * W

        if training and bn.track_running_stats:
            with torch.no_grad():
                mean = x2.mean(dim=(0, 2, 3))
                var = x2.var(dim=(0, 2, 3), unbiased=False)
                bn.running_mean.mul_(1.0 - bn.momentum).add_(bn.momentum * mean)
                bn.running_var.mul_(1.0 - bn.momentum).add_(bn.momentum * var)
            mean = bn.running_mean
            var = bn.running_var
        elif training:
            mean = x2.mean(dim=(0, 2, 3))
            var = x2.var(dim=(0, 2, 3), unbiased=False)
        else:
            mean = bn.running_mean
            var = bn.running_var

        # reshape to (M, C) with stride (C*H*W, W) so each row is one sample
        xc = x2.view(N, C, H * W)
        x2d = xc.permute(0, 2, 1).reshape(M, C)

        mean_e = mean.reshape(1, C)
        var_e = var.reshape(1, C)
        std = torch.sqrt(var_e + self._eps)
        y2d = (x2d - mean_e) / std

        if bn.affine:
            gamma = bn.weight.reshape(1, C)
            beta = bn.bias.reshape(1, C)
            y2d = y2d * gamma + beta

        y2d = y2d.contiguous()
        out = torch.empty(N, C, 1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (C, N)
        _prod_dim1_kernel[grid](y2d, out, M, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
