import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_row_kernel(X, Out,
                        num_classes,
                        BLOCK_K: tl.constexpr):
    """Each program handles one input element, writing one row of the one-hot output."""
    pid_m = tl.program_id(0)
    x_val = tl.load(X + pid_m)  # scalar int32
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < num_classes
    # result[k] = 1 if k == x_val else 0
    result = (offs_k == x_val).to(tl.int64)
    zero_val = tl.zeros((BLOCK_K,), dtype=tl.int64)
    result = tl.where(mask_k, result, zero_val)
    out_ptrs = Out + pid_m * num_classes + offs_k
    tl.store(out_ptrs, result, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape
        self.num_classes = num_classes

    def forward(self, x):
        x_reshaped = torch.reshape(x, self.input_shape)
        M = x_reshaped.numel()
        num_classes = self.num_classes

        out_shape = tuple(self.input_shape) + (num_classes,)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)

        BLOCK_K = triton.next_power_of_2(num_classes)

        # Flatten x_reshaped to 1D for contiguous access
        x_flat = x_reshaped.contiguous().view(-1)

        grid = (M,)
        _one_hot_row_kernel[grid](x_flat, out, num_classes,
                                  BLOCK_K=BLOCK_K)
        return out
