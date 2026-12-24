import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_normalize_kernel(
    x_ptr, out_ptr,
    mean_ptr, rstd_ptr, weight_ptr, bias_ptr,
    C, HW, N,
    BLOCK_HW: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    c0 = pid_c * BLOCK_C
    c_off = c0 + tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    h_off = tl.arange(0, BLOCK_HW)
    h_mask = h_off < HW
    # Load the full (BLOCK_C, BLOCK_HW) tile for this n
    x = tl.load(
        x_ptr + (pid_n * C + c_off)[:, None] * HW + h_off[None, :],
        mask=c_mask[:, None] & h_mask[None, :],
        other=0.0,
    )
    mean = tl.load(mean_ptr + c_off, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + c_off, mask=c_mask, other=0.0)
    weight = tl.load(weight_ptr + c_off, mask=c_mask, other=1.0)
    bias = tl.load(bias_ptr + c_off, mask=c_mask, other=0.0)
    y = (x - mean[None, :]) * rstd[None, :] * weight[None, :] + bias[None, :]
    tl.store(
        out_ptr + (pid_n * C + c_off)[:, None] * HW + h_off[None, :],
        y,
        mask=c_mask[:, None] & h_mask[None, :],
    )


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.height = None
        self.width = None

    def forward(self, x1, x2):
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W

        self.bn1.eval()
        self.bn2.eval()
        with torch.no_grad():
            mean1 = self.bn1.running_mean
            var1 = self.bn1.running_var
            mean2 = self.bn2.running_mean
            var2 = self.bn2.running_var

        eps = self.bn1.eps
        rstd1 = torch.rsqrt(var1 + eps)
        rstd2 = torch.rsqrt(var2 + eps)

        out = torch.empty((B, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)

        BLOCK_HW = 128
        BLOCK_C = 32

        grid1 = (B, triton.cdiv(C1, BLOCK_C))
        _bn_normalize_kernel[grid1](
            x1, out, mean1, rstd1, self.bn1.weight, self.bn1.bias,
            C1, HW, B,
            BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
        )

        out2 = out[:, C1:]
        grid2 = (B, triton.cdiv(C2, BLOCK_C))
        _bn_normalize_kernel[grid2](
            x2, out2, mean2, rstd2, self.bn2.weight, self.bn2.bias,
            C2, HW, B,
            BLOCK_HW=BLOCK_HW, BLOCK_C=BLOCK_C,
        )

        return out
