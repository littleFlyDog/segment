from torch import  nn
import torchvision
import torch
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight


def get_segnet():
    pretrained_net = torchvision.models.resnet18(weights='IMAGENET1K_V1')
    segmodel = nn.Sequential(*list(pretrained_net.children())[:-2])
    segmodel.add_module('final_cov',nn.Conv2d(512,21,kernel_size=1))
    segmodel.add_module('transpose_cov',nn.ConvTranspose2d(21,21,kernel_size=64, padding=16, stride=32))
    w=bilinear_kernel(21, 21, 64)
    segmodel.transpose_cov.weight.data.copy_(w)
    nn.init.xavier_uniform_(segmodel.final_cov.weight)
    return segmodel