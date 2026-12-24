import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _prelu_relu6_kernel(X_ptr, Wt_ptr, OUT_ptr,
                        M, HW, C,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < M

    x = tl.load(X_ptr + offsets, mask=mask)

    # channel index for contiguous (B,C,H,W): c = (flat_idx // (H*W)) % C
    c_idx = (offsets // HW) % C
    w_val = tl.load(Wt_ptr + c_idx, mask=mask)

    # PReLU: x if x>0 else w*x
    t = tl.where(x > 0, x, w_val * x)
    # ReLU6: clamp to [0, 6]
    t = tl.minimum(tl.maximum(t, 0.0), 6.0)

    tl.store(OUT_ptr + offsets, t, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.prelu = nn.PReLU(num_features, init=slope_init)
        self.relu6 = nn.ReLU6()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.contiguous().reshape(-1)
        M = x_flat.numel()
        C = orig_shape[1]
        H = orig_shape[2]
        W = orig_shape[3]
        HW = H * W

        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 4096
        grid = (triton.cdiv(M, BLOCK_SIZE),)

        _prelu_relu6_kernel[grid](
            x_flat, self.prelu.weight, out_flat,
            M, HW, C,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out_flat.reshape(orig_shape)
