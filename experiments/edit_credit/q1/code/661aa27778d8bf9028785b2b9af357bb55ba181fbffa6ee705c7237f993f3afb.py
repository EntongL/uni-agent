import torch
import triton
import triton.language as tl


@triton.jit
def _var_kernel(x_ptr, var_ptr, n_cols, N, R: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * N
    offs = tl.arange(0, R)
    vals = tl.load(base + offs)
    mean = tl.sum(vals) / N
    var = tl.sum((vals - mean) * (vals - mean)) / (N - 1)
    tl.store(var_ptr + pid, var)


@triton.jit
def _apply_kernel(x_ptr, var_ptr, out_ptr, n_cols, R: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * n_cols
    offs = tl.arange(0, R)
    x = tl.load(base + offs)
    var = tl.load(var_ptr + pid)
    tl.store(out_ptr + pid * n_cols + offs, var + x)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        n_cols = H * W
        x2 = x.view(B, C, n_cols)
        x3 = x2.permute(0, 2, 1).contiguous()  # (B, n_cols, C)
        out = torch.empty_like(x3)
        var = torch.empty((B, n_cols), device=x.device, dtype=x.dtype)

        N = C
        R = triton.next_power_of_2(C)
        grid = (B * n_cols,)
        _var_kernel[grid](x3, var, n_cols, N, R=R)
        _apply_kernel[grid](x3, var, out, n_cols, R=R)
        return out.permute(0, 2, 1).reshape(B, C, H, W)
