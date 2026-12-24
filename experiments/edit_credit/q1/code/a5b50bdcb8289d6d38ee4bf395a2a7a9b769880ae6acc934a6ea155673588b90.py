import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, elements_ptr, out_ptr,
                 batch, channels, hw, num_elements,
                 BLOCK_HW: tl.constexpr, BLOCK_E: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (channels * (hw // BLOCK_HW))
    rem = pid % (channels * (hw // BLOCK_HW))
    c = rem // (hw // BLOCK_HW)
    hw_idx = rem % (hw // BLOCK_HW)

    hw_off = hw_idx * BLOCK_HW + tl.arange(0, BLOCK_HW)
    x = tl.load(x_ptr + (b * channels + c) * hw + hw_off)

    e_off = tl.arange(0, BLOCK_E)
    e_mask = e_off < num_elements
    elems = tl.load(elements_ptr + e_off, mask=e_mask, other=0.0)

    match = tl.abs(x[None, :] - elems[:, None]) < 1e-6
    result = tl.max(tl.where(e_mask[:, None], match.to(tl.int32), 0), axis=0)

    tl.store(out_ptr + (b * channels + c) * hw + hw_off, result.to(tl.int8))


@triton.jit
def _split_kernel(x_ptr, out_ptr,
                  batch, channels, hw,
                  s0, s1, s2,
                  BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (channels * (hw // BLOCK_HW))
    rem = pid % (channels * (hw // BLOCK_HW))
    c = rem // (hw // BLOCK_HW)
    hw_idx = rem % (hw // BLOCK_HW)

    hw_off = hw_idx * BLOCK_HW + tl.arange(0, BLOCK_HW)
    x = tl.load(x_ptr + (b * channels + c) * hw + hw_off)

    # part 0: channels [0, s0)
    if c < s0:
        tl.store(out_ptr + ((b * s0 + c) * hw) + hw_off, x)
    # part 1: channels [s0, s0+s1)
    elif c < s0 + s1:
        tl.store(out_ptr + ((b * (s0 + s1) + (c - s0)) * hw) + hw_off, x)
    # part 2: channels [s0+s1, s0+s1+s2)
    else:
        tl.store(out_ptr + ((b * (s0 + s1 + s2) + (c - s0 - s1)) * hw) + hw_off, x)


class ModelNew(nn.Module):
    def __init__(self, input_tensor_shape, elements_shape, split_sizes):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.split_sizes = split_sizes

    def forward(self, x):
        batch, channels, height, width = x.shape
        hw = height * width
        num_elements = self.elements.shape[0]

        mask = torch.empty((batch, channels, height, width), dtype=torch.int8, device=x.device)
        s0, s1, s2 = self.split_sizes
        parts = torch.empty((batch, channels, height, width), dtype=x.dtype, device=x.device)

        BLOCK_HW = 128
        BLOCK_E = 32
        grid = (batch * channels * (hw // BLOCK_HW),)

        _isin_kernel[grid](
            x, self.elements, mask,
            batch, channels, hw, num_elements,
            BLOCK_HW=BLOCK_HW, BLOCK_E=BLOCK_E,
        )
        _split_kernel[grid](
            x, parts,
            batch, channels, hw,
            s0, s1, s2,
            BLOCK_HW=BLOCK_HW,
        )

        part0 = parts[:, :s0]
        part1 = parts[:, s0:s0 + s1]
        part2 = parts[:, s0 + s1:s0 + s1 + s2]
        return mask, (part0, part1, part2)
