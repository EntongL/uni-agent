import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reshape x to input_shape, then one-hot encode (int64) with num_classes classes.
# Output layout: reshape_shape + (num_classes,). Row-major flatten of the reshaped
# tensor gives NELEMS rows; out[flat_e, c] = 1 iff label[flat_e] == c.
# The reshape here keeps the same contiguous linear element order, so mapping a
# flat element index to a flat output row index is exact.


@triton.jit
def _one_hot_kernel(x_flat_ptr, out_ptr,
                    NC,               # num_classes (runtime int)
                    NELEMS,           # total reshaped elements
                    BLOCK_ELEMS: tl.constexpr,
                    BLOCK_C: tl.constexpr,
                    HAS_TAIL_C: tl.constexpr):
    pid_e = tl.program_id(0)
    offs_e = pid_e * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    e_mask = offs_e < NELEMS

    vals = tl.load(x_flat_ptr + offs_e, mask=e_mask, other=0).to(tl.int64)

    c_off = tl.arange(0, BLOCK_C)
    for c_start in tl.range(0, NC, BLOCK_C):
        c_idx = c_start + c_off
        eq = (vals[:, None] == c_idx[None, :])
        out_val = tl.where(eq, 1, 0).to(tl.int64)
        c_ok = c_idx < NC
        omask = e_mask[:, None] & c_ok[None, :]
        tl.store(out_ptr + offs_e[:, None] * NC + c_idx[None, :], out_val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        shape = tuple(int(s) for s in (input_shape if isinstance(input_shape, (tuple, list)) else (input_shape,)))
        self.input_shape = shape
        self.num_classes = int(num_classes)
        prod = 1
        for s in shape:
            prod *= s
        self.nelems = int(prod) if shape else 1

    def forward(self, x):
        x = torch.reshape(x, self.input_shape)
        NC = self.num_classes
        NELEMS = self.nelems
        dev = x.device
        x_flat = x.reshape(-1)

        out = torch.empty((NELEMS, NC), dtype=torch.int64, device=dev)

        BLOCK_C = 32
        BLOCK_ELEMS = 16
        num_eblocks = triton.cdiv(NELEMS, BLOCK_ELEMS)
        grid = (num_eblocks,)
        _one_hot_kernel[grid](x_flat, out, NC, NELEMS,
                              BLOCK_ELEMS=BLOCK_ELEMS, BLOCK_C=BLOCK_C, HAS_TAIL_C=False)

        return out.reshape(tuple(self.input_shape) + (NC,))
