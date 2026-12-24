import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, Out,
                    num_elements, num_classes,
                    NC_PAD: tl.constexpr,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_element = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_elem = offs_element < num_elements

    # Load input values (int32)
    x_vals = tl.load(X + offs_element, mask=mask_elem, other=0)  # int32

    # Class offsets padded to power of 2
    offs_class = tl.arange(0, NC_PAD)
    mask_class = offs_class < num_classes

    # One-hot comparison: (BLOCK_SIZE, 1) == (1, NC_PAD) -> (BLOCK_SIZE, NC_PAD)
    x_exp = x_vals[:, None]
    c_exp = offs_class[None, :]
    oh = (x_exp == c_exp) & (mask_class[None, :] & mask_elem[:, None])
    oh_int = oh.to(tl.int64)

    # Store to flattened output: index = element_idx * num_classes + class_idx
    out_ptrs = Out + offs_element[:, None] * num_classes + offs_class[None, :]
    mask_store = mask_elem[:, None] & mask_class[None, :]
    tl.store(out_ptrs, oh_int, mask=mask_store)


def _next_pow2(n):
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        input_shape = self.input_shape
        num_classes = self.num_classes

        x_reshaped = torch.reshape(x, input_shape)
        num_elements = x_reshaped.numel()

        out_shape = tuple(input_shape) + (num_classes,)
        Out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        x_flat = x_reshaped.contiguous().view(-1)
        Out_flat = Out.view(-1)  # (num_elements * num_classes,)

        NC_PAD = _next_pow2(num_classes)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(num_elements, BLOCK_SIZE),)

        _one_hot_kernel[grid](
            x_flat, Out_flat,
            num_elements, num_classes,
            NC_PAD=NC_PAD,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return Out
