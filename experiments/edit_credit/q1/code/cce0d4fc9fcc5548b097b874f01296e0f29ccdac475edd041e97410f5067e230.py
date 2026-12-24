import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(X_PTR, OUT_PTR,
                              num_classes,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_classes
    x = tl.load(X_PTR + row * num_classes + offs, mask=mask)
    # log_softmax is monotonic with respect to x, so argmax(log_softmax(x)) == argmax(x)
    # But let's compute it properly: log_softmax(x)_i = x_i - log(sum(exp(x)))
    # argmax of log_softmax = argmax of x (since log(sum(exp(x))) is constant across i)
    # So we just need argmax of x along dim=1
    x_masked = tl.where(mask, x, float('-inf'))
    max_val = tl.max(x_masked, axis=0)
    # Find argmax: first index where x == max_val
    is_max = (x_masked == max_val) & mask
    # argmax is the index of the first maximum
    # Use a cumulative approach: argmax = sum of (is_max & (all previous are not max))
    # Simpler: use tl.argmax if available, otherwise compute manually
    # Let's compute argmax by finding the first occurrence of max
    # Create a tensor where each element is its index if it's the first max, else -1
    cumsum_before = tl.cumsum(is_max.to(tl.int32), axis=0)
    # first max has cumsum_before == 1
    first_max_mask = is_max & (cumsum_before == 1)
    argmax_idx = tl.sum(tl.where(first_max_mask, offs, 0).to(tl.int32), axis=0)
    tl.store(OUT_PTR + row, argmax_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(num_classes)
        _logsoftmax_argmax_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
