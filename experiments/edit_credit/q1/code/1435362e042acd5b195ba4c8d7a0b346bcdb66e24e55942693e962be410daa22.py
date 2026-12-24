import torch
import triton
import triton.language as tl


@triton.jit
def _permute_bitwise_xor_kernel(
    x_ptr, out_ptr,
    batch_size, channels, height, width,
    total,
    BLOCK: tl.constexpr,
):
    # x layout: (batch, channels, height, width)  contiguous
    # perm = torch.permute(x, (0,2,3,1))  -> logical (B, H, W, C)
    # y = bitwise_xor(perm, perm.roll(shifts=1, dims=1))
    # roll along dim1 (height) by +1:
    #   y[b,h,w,c] = perm[b,h,w,c] ^ perm[b,(h-1)%H,w,c]
    # out_ptr is the permuted view backed by a (B,C,H,W) buffer with strides
    # (C*H*W, W, 1, H*W); store using those strides.
    total_hw = height * width
    hw = height * width
    chw = channels * height * width

    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)

    for base in range(pid0 * BLOCK, total, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < total

        # iterate over logical (B, H, W, C)
        c = idx % channels
        hw_idx = idx // channels
        w = hw_idx % width
        h = hw_idx // width
        b = idx // total_hw

        offset = ((b * channels + c) * height + h) * width + w
        val = tl.load(x_ptr + offset, mask=mask, other=0)

        prev_h = (h - 1) % height
        prev_offset = ((b * channels + c) * height + prev_h) * width + w
        prev_val = tl.load(x_ptr + prev_offset, mask=mask, other=0)

        result = val ^ prev_val

        # store into permuted-view buffer (strides: b->chw, h->W, w->1, c->H*W)
        out_offset = b * chw + h * width + w + c * hw
        tl.store(out_ptr + out_offset, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        # Return a tensor with the exact layout of torch.permute(x, (0,2,3,1)).
        out = torch.empty((batch_size, channels, height, width),
                          dtype=x.dtype, device=x.device).permute(0, 2, 3, 1)
        BLOCK = 1024
        total = batch_size * height * width * channels
        grid = (256,)
        _permute_bitwise_xor_kernel[grid](
            x, out,
            batch_size, channels, height, width,
            total,
            BLOCK=BLOCK,
            num_warps=8,
        )
        return out
