import torch
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_argmax_kernel(X_ptr, OUT_ptr,
                              num_classes,
                              BLOCK_NC: tl.constexpr):
    row = tl.program_id(0)
    offs_nc = tl.arange(0, BLOCK_NC)
    mask = offs_nc < num_classes
    x = tl.load(X_ptr + row * num_classes + offs_nc, mask=mask)
    # log_softmax is monotonic per row, so argmax(log_softmax(x)) == argmax(x)
    # But compute it faithfully: log_softmax(x_i) = x_i - logsumexp(x)
    # argmax is invariant to subtracting a constant, so just argmax(x)
    m = tl.max(tl.where(mask, x, float('-inf')), axis=0)
    # For argmax we just need the index of the max element
    x_masked = tl.where(mask, x, float('-inf'))
    max_val = tl.max(x_masked, axis=0)
    # Find argmax: compare each element to max, pick first occurrence
    eq = (x_masked == max_val) & mask
    # argmax is the index of the first True
    # Use cumulative sum trick: argmax = sum of (index where eq is first true)
    # Simpler: use tl.argmax if available, else manual
    argmax_idx = tl.argmax(x_masked, axis=0)
    tl.store(OUT_ptr + row, argmax_idx)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty((batch_size,), dtype=torch.int64, device=x.device)
        BLOCK_NC = triton.next_power_of_2(num_classes)
        _logsoftmax_argmax_kernel[(batch_size,)](
            x, out,
            num_classes,
            BLOCK_NC=BLOCK_NC,
        )
        return out
