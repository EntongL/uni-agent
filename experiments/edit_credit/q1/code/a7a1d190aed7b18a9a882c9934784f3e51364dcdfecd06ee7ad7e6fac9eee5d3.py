import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(x, weight, result,
                    batch_size, input_size):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.program_id(2)

    # bmm_result[b, i, j] = sum_k x[b, i, k] * weight[b, k, j]
    acc = tl.zeros((1,), dtype=x.dtype)
    for k in range(input_size):
        x_val = tl.load(x + (b * input_size + i) * input_size + k)
        w_val = tl.load(weight + (b * input_size + k) * input_size + j)
        acc += x_val * w_val

    x_denom = tl.load(x + (b * input_size + i) * input_size + j)
    val = acc / x_denom
    tl.store(result + (b * input_size + i) * input_size + j, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, batch_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.batch_size = batch_size
        self.weight = torch.nn.Parameter(torch.Tensor(batch_size, input_size, input_size))
        torch.nn.init.uniform_(self.weight, -0.1, 0.1)

    def forward(self, x):
        result = torch.empty_like(x)
        _bmm_div_kernel[(self.batch_size, self.input_size, self.input_size)](
            x, self.weight, result,
            self.batch_size, self.input_size)
        return result
