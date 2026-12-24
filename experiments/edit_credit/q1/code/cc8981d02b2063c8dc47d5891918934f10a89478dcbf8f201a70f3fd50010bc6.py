import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(x_ptr, out_ptr,
                      N, C, H, W,
                      pad_t, pad_b, pad_l, pad_r,
                      BLOCK: tl.constexpr):
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r
    total = N * C * out_h * out_w
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    # Each program handles a contiguous chunk
    chunk_size = (total + num_progs - 1) // num_progs
    start = pid * chunk_size
    end = tl.minimum(start + chunk_size, total)
    for off in range(start, end, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < end
        # convert flat output index to (n, c, oh, ow)
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % C
        n = tmp // C
        # map to input coords
        ih = oh - pad_t
        iw = ow - pad_l
        in_mask = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        in_idx = ((n * C + c) * H + ih) * W + iw
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        result = tl.where(val > 0, 1.0, tl.where(val < 0, -1.0, 0.0))
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.zeros((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        grid = (256,)
        BLOCK = 4096
        _pad_sign_kernel[grid](
            x, out, N, C, H, W,
            pad_t, pad_b, pad_l, pad_r,
            BLOCK=BLOCK,
        )
        return out
