import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr, out_ptr, mean_ptr,
    B, C, H, W, mean_dim,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    # input layout: [B, C, H, W]
    # flatten -> [B, C, H*W]; mean over dim mean_dim
    # mean_dim == 0 -> reduce over B, out shape [C, H*W]
    # mean_dim == 1 -> reduce over C, out shape [B, H*W]
    if mean_dim == 0:
        # out index n in [0, C*H*W): c = n // (H*W), hw = n % (H*W)
        hw = H * W
        c = n // hw
        hw_idx = n - c * hw
        total = 0.0
        for b in range(B):
            v = tl.load(x_ptr + ((b * C + c) * H + (hw_idx // W)) * W + (hw_idx % W))
            total += v
        res = total / B
        m = tl.load(mean_ptr)
        tl.store(out_ptr + n, res + m)
    else:
        # out index n in [0, B*H*W): b = n // (H*W), hw = n % (H*W)
        hw = H * W
        b = n // hw
        hw_idx = n - b * hw
        total = 0.0
        for c in range(C):
            v = tl.load(x_ptr + ((b * C + c) * H + (hw_idx // W)) * W + (hw_idx % W))
            total += v
        res = total / C
        m = tl.load(mean_ptr)
        tl.store(out_ptr + n, res + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if len(shape) == 4:
            B, C, H, W = shape
        else:
            B, C, H, W = shape[0], shape[1], 1, shape[2]
        hw = H * W
        if self.mean_dim == 0:
            out_numel = C * hw
        else:
            out_numel = B * hw
        out = torch.empty((out_numel,), dtype=x.dtype, device=x.device)
        _flatten_mean_kernel[(out_numel,)](
            x, out, self.mean,
            B, C, H, W, self.mean_dim,
            BLOCK=1,
        )
        return out
