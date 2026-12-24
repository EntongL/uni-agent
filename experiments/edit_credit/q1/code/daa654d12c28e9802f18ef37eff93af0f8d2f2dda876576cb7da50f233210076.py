import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(
    bn_out_ptr, out_ptr,
    total_rows,
    NUM_FEATURES: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
):
    # bn_out shape: [batch_size, NUM_FEATURES, H, W]
    # out shape: [batch_size, 1, H, W]
    # out[b, 0, h, w] = prod_c(bn_out[b, c, h, w])
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    for row in range(pid, total_rows, num_progs):
        b = row // H
        h = row % H
        w_off = tl.arange(0, W)

        result = tl.zeros((W,), dtype=bn_out_ptr.dtype.element_ty)
        for c in tl.range(0, NUM_FEATURES):
            ptr = bn_out_ptr + b * NUM_FEATURES * H * W + c * H * W + h * W + w_off
            val = tl.load(ptr)
            if c == 0:
                result = val
            else:
                result = result * val

        tl.store(out_ptr + b * H * W + h * W + w_off, result)


class ModelNew(nn.Module):
    def __init__(self, num_features=3, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batchnorm2d = nn.BatchNorm2d(
            num_features, eps=eps, momentum=momentum, affine=affine, track_running_stats=track_running_stats
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, C, H, W = x.shape
        # Use PyTorch batchnorm to get the normalized values
        bn_out = self.batchnorm2d(x)
        out = torch.empty(batch_size, 1, H, W, device=x.device, dtype=x.dtype)

        total_rows = batch_size * H
        grid = (256,)
        _prod_kernel[grid](
            bn_out, out,
            total_rows,
            NUM_FEATURES=C, H=H, W=W,
        )
        return out
