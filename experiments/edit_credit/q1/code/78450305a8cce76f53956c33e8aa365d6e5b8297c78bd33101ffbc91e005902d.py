import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    HW,
    num_wb,
    num_out_wb,
    num_wb_i,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    HW_i = HW.to(tl.int32)
    W_i = W.to(tl.int32)
    Hnwb_i = num_wb_i.to(tl.int32)
    C_HW_i = (C * HW).to(tl.int32)

    for wb in tl.range(pid, num_out_wb, step):
        # row (b, h) and its base linear element index, all scalar
        row = wb // num_wb
        w0 = (wb - row * num_wb) * BLOCK_W
        b = row // H
        h = row - b * H
        base = b * C_HW_i + h * W_i + w0

        # reduce over C (channel dim), load vector of C scalars per w
        m = tl.full([BLOCK_C], float("-inf"), tl.float32)
        for c in range(C):
            v = tl.load(x_ptr + (base + c * HW_i).to(tl.int32))
            m = tl.maximum(m, v)
        r = tl.log2(tl.max(m))
        tl.store(out_ptr + (base + b * HW_i).to(tl.int32), r)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_W = 128
        BLOCK_C = triton.next_power_of_2(max(1, C))
        HW = H * W
        num_wb = W // BLOCK_W
        num_out_wb = B * H * num_wb

        # fixed small 1D grid; tile over output word-blocks
        grid = (64,)
        _max_log2_kernel[grid](
            x, out, B, C, H, W, HW, num_wb, num_out_wb, B * H,
            BLOCK_C=BLOCK_C,
        )
        return out
