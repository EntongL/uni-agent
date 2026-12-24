import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(x_ptr, y_ptr, out_ptr,
                      batch_size, seq_len, features,
                      BLOCK_S: tl.constexpr, BLOCK_F: tl.constexpr):
    b = tl.program_id(0)
    s_off = tl.arange(0, BLOCK_S)
    f_off = tl.arange(0, BLOCK_F)
    s_mask = s_off < seq_len
    f_mask = f_off < features

    # x: [batch, seq_len, features]
    x = tl.load(x_ptr + b * seq_len * features
                + s_off[:, None] * features + f_off[None, :],
                mask=s_mask[:, None] & f_mask[None, :], other=0.0)
    # y: [batch, features, features]
    y = tl.load(y_ptr + b * features * features
                + f_off[:, None] * features + f_off[None, :],
                mask=f_mask[:, None] & f_mask[None, :], other=0.0)

    # result[b, s] = sum_f x[b, s, f] * y[b, f, f]
    prod = x * y[None, :, :]
    result = tl.sum(prod, axis=1) / seq_len

    tl.store(out_ptr + b * seq_len + s_off, result, mask=s_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        batch_size, seq_len, features = x.shape
        out = torch.empty((batch_size, seq_len), device=x.device, dtype=x.dtype)
        BLOCK_S = triton.next_power_of_2(seq_len)
        BLOCK_F = triton.next_power_of_2(features)
        _bmm_mean_kernel[(batch_size,)](
            x, y, out,
            batch_size, seq_len, features,
            BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F,
        )
        return out
