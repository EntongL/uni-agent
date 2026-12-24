import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        # Reference forward: softmax over weight rows, multinomial draws over
        # the sampled rows, then mm(input, weight.t()); the returned tensor is
        # that mm, so the softmax/multinomial branches do not feed the result.
        probabilities = torch.softmax(self.weight, dim=1)
        samples = torch.multinomial(probabilities, self.num_samples, replacement=True)
        result = torch.mm(input_tensor, self.weight.t())
        return result
