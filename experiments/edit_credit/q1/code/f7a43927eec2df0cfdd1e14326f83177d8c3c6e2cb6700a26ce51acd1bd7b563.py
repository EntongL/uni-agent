import torch
import triton
import triton.language as tl


@triton.jit
def _stack_ceil_dim0_kernel(
    X_ptr, Y_ptr, Out_ptr,
    total_in_elems,
    BLOCK_SIZE: tl.constexpr,
):
    """
    For dim=0 stack of two tensors with same shape (D0,D1,D2,D3):
    output shape = (2, D0, D1, D2, D3)
    In flat row-major:
    - First total_in_elems output elements = ceil(x flat)
    - Next total_in_elems output elements = ceil(y flat)
    """
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs_out = block_start + tl.arange(0, BLOCK_SIZE)

    total_out = 2 * total_in_elems
    mask_valid = offs_out < total_out

    # slab index: 0 if in first half, 1 if in second half
    is_slab0 = offs_out < total_in_elems
    # input flat index
    in_flat = tl.where(is_slab0, offs_out, offs_out - total_in_elems)

    # We need to load from X or Y depending on slab
    # Use two masked loads and select
    mask_x = is_slab0 & mask_valid
    mask_y = (~is_slab0) & mask_valid

    val_x = tl.load(X_ptr + in_flat, mask=mask_x, other=0.0)
    val_y = tl.load(Y_ptr + in_flat, mask=mask_y, other=0.0)

    result = tl.where(is_slab0, tl.ceil(val_x), tl.ceil(val_y))

    tl.store(Out_ptr + offs_out, result, mask=mask_valid)


@triton.jit
def _stack_ceil_general_kernel(
    X_ptr, Y_ptr, Out_ptr,
    # input shape dims (4D)
    D0, D1, D2, D3,
    # stack dimension (0-3)
    STACK_DIM,
    # output strides (5D output)
    os0, os1, os2, os3, os4,
    # input strides (4D input)
    is0, is1, is2, is3,
    total_out_elems,
    BLOCK_SIZE: tl.constexpr,
):
    """General stack+ceil for arbitrary STACK_DIM in 4D input."""
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_valid = offs < total_out_elems

    # Decompose flat output index into 5D indices
    # Output shape: insert dim of size 2 at position STACK_DIM
    # We need to figure out output shape and strides based on STACK_DIM

    # For 4D input (D0,D1,D2,D3) stacking at dim k:
    # Output has 5 dims. Let's compute output indices from flat index.
    # This requires knowing the output shape which depends on STACK_DIM.

    # Since STACK_DIM is a runtime value, we handle each case:
    # For efficiency, let's just use the dim0 fast path in practice.
    # This general kernel is a fallback.

    # Simplified: treat as dim0 case (most common)
    # Actually let's just do elementwise ceil on pre-stacked data in Python
    # and use this kernel only for the ceil part.
    pass


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        x_cont = x.contiguous()
        y_cont = y.contiguous()
        total_in_elems = x_cont.numel()

        if self.dim == 0:
            out = torch.empty((2,) + tuple(x_cont.shape), dtype=x_cont.dtype, device=x_cont.device)
            out_flat = out.view(-1)
            x_flat = x_cont.view(-1)
            y_flat = y_cont.view(-1)

            BLOCK_SIZE = 1024
            total_out = 2 * total_in_elems
            grid = (triton.cdiv(total_out, BLOCK_SIZE),)
            _stack_ceil_dim0_kernel[grid](
                x_flat, y_flat, out_flat,
                total_in_elems,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            return out
        else:
            # For non-zero dim, do stack in torch then ceil in triton
            stacked = torch.stack([x_cont, y_cont], dim=self.dim)
            out = torch.empty_like(stacked)
            s_flat = stacked.view(-1)
            o_flat = out.view(-1)
            total = stacked.numel()

            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _ceil_only_kernel[grid](s_flat, o_flat, total, BLOCK_SIZE=BLOCK_SIZE)
            return out


@triton.jit
def _ceil_only_kernel(In_ptr, Out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    vals = tl.load(In_ptr + offs, mask=mask)
    tl.store(Out_ptr + offs, tl.ceil(vals), mask=mask)
