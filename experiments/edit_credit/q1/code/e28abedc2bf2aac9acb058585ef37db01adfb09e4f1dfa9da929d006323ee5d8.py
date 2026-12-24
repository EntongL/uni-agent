import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    num_wb = W // BLOCK_W
    num_out_wb = B * H * num_wb
    step = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C
    offs_w = tl.arange(0, BLOCK_W)

    HW_i = HW.to(tl.int32)
    W_i = W.to(tl.int32)
    Hnwb = (H * num_wb).to(tl.int32)
    C_HW = (C * HW).to(tl.int32)

    for wb in tl.range(pid, num_out_wb, step):
        b = wb // (H * num_wb)
        rem = wb % (H * num_wb)
        h = rem // num_wb
        wb_w = rem % num_wb
        w0 = wb_w * BLOCK_W
        wcol = w0 + offs_w

        bHW = b * HW_i
        base_i = (bHW + h * W_i + wcol[:, None]).to(tl.int32)
        ptrs = x_ptr + base_i + offs_c[None, :] * HW_i
        vals = tl.load(ptrs, mask=c_mask[None, :], other=float("-inf"))
        m = tl.max(vals, axis=1)  # [BLOCK_W]
        res = tl.log2(m)
        out_i = (b * HW_i + h * W_i + wcol).to(tl.int32)
        tl.store(out_ptr + out_i, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_W = 32
        BLOCK_C = triton.next_power_of_2(max(1, C))
        if B >= 256:
            grid = (256,)
        else:
            grid = (B,)
        _max_log2_kernel[grid](
            x, out, B, C, H, W,
            BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W,
        )
        return out
