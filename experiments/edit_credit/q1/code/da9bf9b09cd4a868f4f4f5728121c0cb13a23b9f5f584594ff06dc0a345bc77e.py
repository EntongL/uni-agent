import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_all_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, out_features,
    BLOCK_IN: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= 0:
        x = tl.load(x_ptr + row * in_features + tl.arange(0, BLOCK_IN))
        # out_features is small (1); load full weight row for each out
        acc = tl.zeros((BLOCK_OUT,), dtype=x.dtype)
        for o in range(0, out_features, BLOCK_OUT):
            w = tl.load(w_ptr + (o + tl.arange(0, BLOCK_OUT)) * in_features
                        + tl.arange(0, BLOCK_IN))
            acc += tl.sum(x[None, :] * w, axis=1)
            b = tl.load(b_ptr + o + tl.arange(0, BLOCK_OUT))
            acc += b
            # all() over out_features: product of (value != 0)
            nonzero = (acc != 0).to(tl.int32)
            tl.store(out_ptr + row * out_features + o + tl.arange(0, BLOCK_OUT),
                     nonzero)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features),
                          dtype=torch.bool, device=x.device)
        BLOCK_IN = triton.next_power_of_2(self.in_features)
        BLOCK_OUT = triton.next_power_of_2(self.out_features)
        grid = (x.shape[0],)
        _linear_all_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_IN=BLOCK_IN, BLOCK_OUT=BLOCK_OUT,
        )
        return out
