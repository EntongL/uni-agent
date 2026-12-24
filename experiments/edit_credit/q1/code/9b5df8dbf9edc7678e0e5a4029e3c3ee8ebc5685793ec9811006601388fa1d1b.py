import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool1d_unsqueeze_kernel(
    x_ptr,
    out_ptr,
    N,          # batch_size
    C,          # in_channels
    W,          # width
    BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    x_base = x_ptr + (b * C + c) * W
    offs_w = tl.arange(0, BLOCK_W)
    mask = offs_w < W

    acc = tl.zeros([BLOCK_W], dtype=x_ptr.dtype.element_ty)
    total = 0
    while total < W:
        cur = total + offs_w
        cur_mask = cur < W
        vals = tl.load(x_base + cur, mask=cur_mask, other=0.0)
        acc += vals
        total += BLOCK_W

    mean = tl.sum(acc) / W

    # out shape: [N, C, 1, 1]; element index = ((b*C + c) * 1 + 0) * 1 + 0
    out_idx = (b * C + c)
    tl.store(out_ptr + out_idx, mean)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, W = x.shape
        out = torch.empty((N, C, 1, 1), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(W)
        grid = (N * C,)
        _adaptive_avgpool1d_unsqueeze_kernel[grid](
            x, out, N, C, W, BLOCK_W=BLOCK_W
        )
        return out
