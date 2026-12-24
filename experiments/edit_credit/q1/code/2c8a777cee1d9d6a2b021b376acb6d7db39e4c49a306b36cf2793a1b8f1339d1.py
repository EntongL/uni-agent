import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(x_ptr, out_ptr, input_dim1, input_dim2,
                               batch_size, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    # result length is input_dim2 - input_dim1
    result_len = input_dim2 - input_dim1
    offs = tl.arange(0, BLOCK)
    mask = offs < result_len
    # left: x[:, input_dim1 + offs]  (flattened index)
    left = tl.load(x_ptr + b * (input_dim2) + (input_dim1 + offs),
                   mask=mask, other=0.0)
    # right: x[:, input_dim1 + input_dim1 + offs]
    right = tl.load(x_ptr + b * (input_dim2) + (input_dim1 + input_dim1 + offs),
                    mask=mask, other=0.0)
    result = tl.logical_or(left != 0, right != 0).to(tl.float32)
    tl.store(out_ptr + b * result_len + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        result_len = self.input_dim2 - self.input_dim1
        out = torch.empty((batch_size, result_len), device=x.device, dtype=torch.float32)
        BLOCK = 16
        _flatten_logical_or_kernel[(batch_size,)](
            x, out, self.input_dim1, self.input_dim2, batch_size,
            BLOCK=BLOCK,
        )
        return out
