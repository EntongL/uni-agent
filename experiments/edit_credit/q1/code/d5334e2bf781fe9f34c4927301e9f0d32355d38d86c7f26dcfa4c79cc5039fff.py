import torch
import triton
import triton.language as tl


@triton.jit
def _linear_ge_cosine_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, input_dim, embed_dim, threshold,
    BLOCK_IN: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    # x: [batch, input_dim], w: [embed_dim, input_dim], b: [embed_dim]
    # fc: out = x @ w.T + b  -> [batch, embed_dim]
    # ge: mask = out >= threshold
    # cosine_similarity(mask, y) over embed_dim axis
    in_off = tl.arange(0, BLOCK_IN)
    e_off = tl.arange(0, BLOCK_E)
    in_mask = in_off < input_dim
    e_mask = e_off < embed_dim

    # load x row: [batch, input_dim]
    x = tl.load(x_ptr + pid * input_dim + in_off, mask=in_mask, other=0.0)

    # compute fc output for this batch row: [embed_dim]
    # w: [embed_dim, input_dim]; w[e, in]
    w = tl.load(w_ptr + e_off[:, None] * input_dim + in_off[None, :],
                mask=e_mask[:, None] & in_mask[None, :], other=0.0)
    fc_out = tl.sum(w * x[None, :], axis=1)  # [embed_dim]
    b = tl.load(b_ptr + e_off, mask=e_mask, other=0.0)
    fc_out = fc_out + b

    mask = (fc_out >= threshold).to(tl.float32)  # [embed_dim]

    # cosine similarity with y row
    y = tl.load(y_ptr + pid * embed_dim + e_off, mask=e_mask, other=0.0)
    dot = tl.sum(mask * y)
    norm_m = tl.sqrt(tl.sum(mask * mask))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_m * norm_y
    result = tl.where(denom == 0, 0.0, dot / denom)

    tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, threshold, embed_dim):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.embed_dim = embed_dim
        self.input_dim = input_dim
        self.fc = torch.nn.Linear(input_dim, embed_dim)

    def forward(self, x, y):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        w = self.fc.weight
        b = self.fc.bias
        grid = (x.shape[0],)
        _linear_ge_cosine_kernel[grid](
            x, y, w, b, out,
            x.shape[0], self.input_dim, self.embed_dim, self.threshold,
            BLOCK_IN=128, BLOCK_E=64,
        )
        return out
