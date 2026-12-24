import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_kernel(X, W, OUT,
                        C, HW,
                        BLOCK_HW: tl.constexpr):
    pid_nc = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_offsets = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < HW

    x_ptrs = X + pid_nc * HW + hw_offsets
    x_vals = tl.load(x_ptrs, mask=hw_mask, other=0.0)

    # c_idx = pid_nc % C
    c_idx = pid_nc % C
    w_val = tl.load(W + c_idx)

    # PReLU: x if x > 0 else w * x
    prelu = tl.where(x_vals > 0, x_vals, w_val * x_vals)

    # ReLU6: clip to [0, 6]
    result = tl.minimum(tl.maximum(prelu, 0.0), 6.0)

    out_ptrs = OUT + pid_nc * HW + hw_offsets
    tl.store(out_ptrs, result, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.num_features = num_features
        self.slope_init = slope_init
        # nn.PReLU(num_features, init=slope_init) initializes weight to slope_init
        self.weight = nn.Parameter(torch.full((num_features,), slope_init, dtype=torch.float32))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        NC = N * C
        x_2d = x.view(NC, HW)
        out = torch.empty_like(x_2d)

        BLOCK_HW = 2048
        grid = (NC, triton.cdiv(HW, BLOCK_HW))

        _prelu_relu6_kernel[grid](x_2d, self.weight, out,
                                   C, HW,
                                   BLOCK_HW=BLOCK_HW)
        return out.view(N, C, H, W)
