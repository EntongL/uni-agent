import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: reshape x to input_shape (contiguous element order preserved), then
# one-hot encode to int64 with num_classes classes -> shape input_shape + (NC,).
#
# Because reshape of a contiguous tensor preserves linear element order, the
# flattened reshaped tensor is exactly the contiguous flat input. Output is
# allocated directly at the final logical shape (row-major contiguous), so a flat
# row index maps identically; no torch.reshape / .view is required in Python.


@triton.jit
def _one_hot_flat_kernel(x_flat_ptr, out_ptr,
                         NC,               # num_classes (runtime int)
                         NELEMS,           # total reshaped elements (rows)
                         BLOCK_ELEMS: tl.constexpr,
                         BLOCK_C: tl.constexpr):
    pid_e = tl.program_id(0)
    offs_e = pid_e * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    e_mask = offs_e < NELEMS

    vals = tl.load(x_flat_ptr + offs_e, mask=e_mask, other=0).to(tl.int64)

    c_off = tl.arange(0, BLOCK_C)
    for c_start in tl.range(0, NC, BLOCK_C):
        c_idx = c_start + c_off
        eq = (vals[:, None] == c_idx[None, :])
        out_val = tl.where(eq, 1, 0).to(tl.int64)
        omask = e_mask[:, None] & (c_idx[None, :] < NC)
        tl.store(out_ptr + offs_e[:, None] * NC + c_idx[None, :], out_val, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super().__init__()
        if isinstance(input_shape, int):
            shape = (int(input_shape),)
        else:
            shape = tuple(int(s) for s in input_shape)
        self.input_shape = shape
        self.num_classes = int(num_classes)
        prod = 1
        for s in shape:
            prod *= s
        self.nelems = int(prod) if shape else 1

    def forward(self, x):
        NC = self.num_classes
        NELEMS = self.nelems
        dev = x.device

        # x arrives contiguous in the same linear order as the reshaped view;
        # read it directly as a flat int32 stream (its .data_ptr base).
        x_flat_ptr = x

        # Allocate the final logical output shape directly (contiguous row-major);
        # flat row index == reshaped row-major element index, so no reshape needed.
        out = torch.empty(tuple(self.input_shape) + (NC,), dtype=torch.int64, device=dev)

        BLOCK_C = 32
        BLOCK_ELEMS = 16
        num_eblocks = triton.cdiv(NELEMS, BLOCK_ELEMS)
        _one_hot_flat_kernel[(num_eblocks,)](x_flat_ptr, out, NC, NELEMS,
                                             BLOCK_ELEMS=BLOCK_ELEMS, BLOCK_C=BLOCK_C)
        return out
