import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(x_ptr, out_ptr, N, C, H, W, patch_h, patch_w,
                         num_patch_h, num_patch_w):
    # Each program handles one (n, c, r, col) combination
    # pid encodes (n, c, r, col)
    pid = tl.program_id(0)
    # Total programs: N * C * patch_h * patch_w
    # Decode: n, c, r, col
    col = pid % patch_w
    r = (pid // patch_w) % patch_h
    c = (pid // (patch_w * patch_h)) % C
    n = pid // (patch_w * patch_h * C)

    # Sum x[n, c, pr*patch_h + r, pc*patch_w + col]^2 over all pr, pc
    # pr in [0, num_patch_h), pc in [0, num_patch_w)
    total = tl.zeros((), dtype=tl.float32)
    for pr in range(num_patch_h):
        for pc in range(num_patch_w):
            row = pr * patch_h + r
            col_idx = pc * patch_w + col
            val = tl.load(x_ptr + n * C * H * W + c * H * W + row * W + col_idx)
            total += val * val

    result = tl.rsqrt(total + 1e-8)
    # Store to out[n, c*patch_h*patch_w + r*patch_w + col, 0]
    out_idx = n * C * patch_h * patch_w + c * patch_h * patch_w + r * patch_w + col
    tl.store(out_ptr + out_idx, result)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        N, C, H, W = x.shape
        patch_h, patch_w = self.patch_size
        num_patch_h = H // patch_h
        num_patch_w = W // patch_w

        out_shape = (N, C * patch_h * patch_w, 1)
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)

        total_programs = N * C * patch_h * patch_w
        grid = (total_programs,)

        _unfold_rsqrt_kernel[grid](
            x, out, N, C, H, W, patch_h, patch_w,
            num_patch_h, num_patch_w
        )

        return out
