import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rot90_gt_kernel(X, Out, M, H, W, threshold,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base = X + pid * H * W
    out_base = Out + pid * H * W

    r = offs // W
    c = offs % W

    # rot90(k=1, dims=(1,2)) on a (H,W) plane: out[r, c] = x[W-1-c, r]
    sr = W - 1 - c
    sc = r
    src_off = sr * W + sc

    mask = offs < H * W
    x = tl.load(base + src_off, mask=mask)
    b = (x > threshold).to(tl.int8)
    tl.store(out_base + offs, b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        shape = self.tensor.shape
        M = shape[0]
        H = shape[1]
        W = shape[2]
        plane = H * W
        out = torch.empty((M, H, W), dtype=torch.bool, device=self.tensor.device)

        BLOCK_SIZE = triton.next_power_of_2(plane)
        _rot90_gt_kernel[(M,)](
            self.tensor, out, M, H, W, threshold, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
