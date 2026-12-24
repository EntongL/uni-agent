import torch
import triton
import triton.language as tl


@triton.jit
def _threshold_sigmoid_sigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # gaussian_noise = Threshold(threshold=0, value=0):
    # x_out = x if x > threshold else value  =>  max(x, 0.0)
    t = tl.maximum(x, 0.0)
    # sigmoid
    s1 = tl.sigmoid(t)
    # sigmoid2
    s2 = tl.sigmoid(s1)
    tl.store(y_ptr + offsets, s2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_channels, kernel_size, sigma):
        super(ModelNew, self).__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        x_flat = x.reshape(-1)
        y_flat = y.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _threshold_sigmoid_sigmoid_kernel[grid](x_flat, y_flat, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y


if __name__ == "__main__":
    x = torch.randn(64, 128)
    ref = torch.nn.Threshold(0, 0)
    sig = torch.nn.Sigmoid()
    expected = sig(sig(ref(x)))
    m = ModelNew(128, (1, 1), 0.1)
    out = m(x)
    print("max err:", (out - expected).abs().max().item())
