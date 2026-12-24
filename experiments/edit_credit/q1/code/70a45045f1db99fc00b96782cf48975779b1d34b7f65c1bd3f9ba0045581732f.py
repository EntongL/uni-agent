import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(x_ptr, y_ptr, out_ptr,
                      seq_len: tl.constexpr, features: tl.constexpr):
    b = tl.program_id(0)
    # x[b]: (seq_len, features), y[b]: (features, features)
    # result[b, j] = mean_i sum_k x[b, i, k] * y[b, k, j]
    i = tl.arange(0, seq_len)
    k = tl.arange(0, features)
    j = tl.arange(0, features)
    # load x[b, i, k]
    x = tl.load(x_ptr + b * seq_len * features + i[:, None] * features + k[None, :])
    # load y[b, k, j]
    y = tl.load(y_ptr + b * features * features + k[:, None] * features + j[None, :])
    # product: sum over k -> (seq_len, features)
    prod = tl.sum(x[:, :, None] * y[None, :, :], axis=1)  # (seq_len, features)
    result = tl.sum(prod, axis=0) / seq_len  # (features,)
    tl.store(out_ptr + b * features + j, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        batch_size, seq_len, features = x.shape
        out = torch.empty((batch_size, features), device=x.device, dtype=x.dtype)
        _bmm_mean_kernel[(batch_size,)](x, y, out,
                                         seq_len=seq_len, features=features)
        return out
