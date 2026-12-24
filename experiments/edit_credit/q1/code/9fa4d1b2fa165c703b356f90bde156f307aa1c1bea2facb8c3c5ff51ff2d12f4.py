import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    OH,
    OW,
    BLOCK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)

    base = x_ptr + pid_n * C * H * W + pid_c * H * W
    out_base = out_ptr + pid_n * C * OH * OW + pid_c * OH * OW

    w_off = tl.arange(0, BLOCK_W)
    mask_w = w_off < OW

    # input rows for the two vertical positions of the 2x2 window
    in_row0 = pid_oh * 2
    in_row1 = pid_oh * 2 + 1

    # row 0 of the 2x2 window
    addr0 = base + in_row0 * W + w_off
    m0 = tl.load(addr0, mask=mask_w, other=float("-inf"))

    # row 1 of the 2x2 window
    addr1 = base + in_row1 * W + w_off
    m1 = tl.load(addr1, mask=mask_w, other=float("-inf"))

    # max over the 2x2 window (vertical pair)
    val = tl.maximum(m0, m1)

    out_addr = out_base + pid_oh * OW + w_off
    tl.store(out_addr, val, mask=mask_w)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        OH = H // 2
        OW = W // 2

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_W = triton.next_power_of_2(OW)

        grid = (N, C, OH)
        _maxpool2d_kernel[grid](
            x,
            out,
            N,
            C,
            H,
            W,
            OH,
            OW,
            BLOCK_W=BLOCK_W,
        )
        return out
