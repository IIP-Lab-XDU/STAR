""" STN (DoesFS)"""
import itertools
import numpy as np

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd import Variable

# # deformation modules
# self.stn = TPSSpatialTransformer(resolutions=[16], grid_size=10)
# self.rt_stn = RTSpatialTransformer(resolutions=[16])

class LocalisationNet(nn.Module):
    def __init__(self, res, num_output, target_control_points, kernel_size: list = None, need_pool: list = None):
        super().__init__()
        if kernel_size is None:
            kernel_size = [5, 5]
        if need_pool is None:
            need_pool = [True, True]
        self.channels = {
            4: 512,
            8: 512,
            16: 256, #512,
            32: 512,
            64: 512,
            128: 256,
            256: 128,
            512: 64,
            1024: 32,
        }
        # self.channels = {
        #     4: 512,
        #     8: 512,
        #     16: 512,
        #     32: 512,
        #     64: 512,
        #     128: 256,
        #     256: 128,
        #     512: 64,
        #     1024: 32,
        # }
        in_channels = self.channels[res]
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=128, kernel_size=kernel_size[0]),
            *[nn.MaxPool2d(kernel_size=2, stride=2), nn.ReLU()] if need_pool[0] else [nn.ReLU()],
            nn.Conv2d(in_channels=128, out_channels=64, kernel_size=kernel_size[1]),
            # nn.Dropout2d(p=0.1),
            *[nn.MaxPool2d(kernel_size=2, stride=2), nn.ReLU()] if need_pool[1] else [nn.ReLU()]
        )

        with torch.no_grad():
            inp = torch.randn([1, in_channels, res, res])
            out = self.conv(inp)
            _, c, h, w = out.shape
        self.size = c * h * w
        self.fc = nn.Sequential(
            nn.Linear(self.size, 64),
            nn.ReLU(),
            # nn.Dropout(p=0.1)
            nn.Linear(64, num_output)
        )
        self.bias = target_control_points.view(-1)
        self.fc[-1].bias.data.copy_(self.bias)
        self.fc[-1].weight.data.zero_()

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.conv(x)
        x = x.view(-1, self.size)
        x = self.fc(x)
        return x.view(batch_size, -1, 2)

# phi(x1, x2) = r^2 * log(r), where r = ||x1 - x2||_2
def compute_partial_repr(input_points, control_points):
    N = input_points.size(0)
    M = control_points.size(0)
    pairwise_diff = input_points.view(N, 1, 2) - control_points.view(1, M, 2)
    # original implementation, very slow
    # pairwise_dist = torch.sum(pairwise_diff ** 2, dim = 2) # square of distance
    pairwise_diff_square = pairwise_diff * pairwise_diff
    pairwise_dist = pairwise_diff_square[:, :, 0] + pairwise_diff_square[:, :, 1]
    repr_matrix = 0.5 * pairwise_dist * torch.log(pairwise_dist)
    # fix numerical error for 0 * log(0), substitute all nan with 0
    mask = repr_matrix != repr_matrix
    repr_matrix.masked_fill_(mask, 0)
    return repr_matrix

class TPSGridGenerator(nn.Module):
    def __init__(self, target_control_points, target_height, target_width):
        super().__init__()
        N = target_control_points.shape[0]
        self.num_points = N
        self.height = target_height
        self.width = target_width
        target_control_points = target_control_points.float()

        # create padded kernel matrix
        forward_kernel = torch.zeros(N + 3, N + 3)
        target_control_partial_repr = compute_partial_repr(target_control_points, target_control_points)
        forward_kernel[:N, :N].copy_(target_control_partial_repr)
        forward_kernel[:N, -3].fill_(1)
        forward_kernel[-3, :N].fill_(1)
        forward_kernel[:N, -2:].copy_(target_control_points)
        forward_kernel[-2:, :N].copy_(target_control_points.transpose(0, 1))
        # compute inverse matrix
        inverse_kernel = torch.inverse(forward_kernel)

        # create target coordinate matrix
        HW = target_height * target_width
        target_coordinate = list(itertools.product(range(target_height), range(target_width)))
        target_coordinate = torch.Tensor(target_coordinate)  # HW x 2
        Y, X = target_coordinate.split(1, dim=1)
        Y = Y * 2 / (target_height - 1) - 1
        X = X * 2 / (target_width - 1) - 1
        target_coordinate = torch.cat([X, Y], dim=1)  # convert from (y, x) to (x, y)
        target_coordinate_partial_repr = compute_partial_repr(target_coordinate, target_control_points)
        target_coordinate_repr = torch.cat([
            target_coordinate_partial_repr, torch.ones(HW, 1), target_coordinate
        ], dim=1)

        # register precomputed matrices
        self.register_buffer('inverse_kernel', inverse_kernel)
        self.register_buffer('padding_matrix', torch.zeros(3, 2))
        self.register_buffer('target_coordinate_repr', target_coordinate_repr)

    def forward(self, source_control_points):
        assert source_control_points.ndimension() == 3
        assert source_control_points.size(1) == self.num_points
        assert source_control_points.size(2) == 2
        batch_size = source_control_points.size(0)

        Y = torch.cat([source_control_points, Variable(self.padding_matrix.expand(batch_size, 3, 2))], dim=1)
        mapping_matrix = torch.matmul(Variable(self.inverse_kernel), Y)
        source_coordinate = torch.matmul(Variable(self.target_coordinate_repr), mapping_matrix)
        return source_coordinate.view(batch_size, self.height, self.width, 2)


class TPSSpatialTransformerBlock(nn.Module):
    def __init__(self, res, target_control_points, grid_size=10): # TPSSpatialTransformerBlock(res=16, target_control_points=target_control_points, grid_size=10)
        super().__init__()
        nums = grid_size**2
        kernel_size = [3 if res == 8 else 5, 5]
        need_pool = [False if res == 8 else True, True]
        self.target_control_points = target_control_points
        self.loc_net = LocalisationNet(res=res, num_output=nums*2, target_control_points=target_control_points,
                                       kernel_size=kernel_size, need_pool=need_pool)
        self.tps_grid_gen = TPSGridGenerator(target_control_points=target_control_points,
                                             target_height=res, target_width=res)

    def forward(self, x, alpha=1.):
    # def forward(self, x, alpha=0.5):
        batch = x.shape[0]
        source_control_points = self.loc_net(x)
        if alpha != 1.:
            source = self.loc_net.bias.to(x.device).view(1, -1, 2).repeat(batch, 1, 1)
            source_control_points = source * (1-alpha) + source_control_points * alpha
        grid = self.tps_grid_gen(source_control_points)
        transformed_x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)

        return transformed_x, grid


class TPSSpatialTransformer(nn.Module):
    def __init__(self, grid_size=10, resolutions: list = None): # resolutions=[16], grid_size=10
        super().__init__()
        assert isinstance(grid_size, int) or isinstance(grid_size, list)
        if isinstance(grid_size, int):
            grid_size = [grid_size] * len(resolutions)
        if resolutions is None:
            resolutions = [8*(2**i) for i in range(4)]
        self.resolutions = resolutions
        r1 = r2 = 0.95

        stns = []
        for res, gs in zip(resolutions, grid_size):
            target_control_points = torch.Tensor(list(itertools.product(
                np.arange(-r1, r1 + 0.00001, 2.0 * r1 / (gs - 1)),
                np.arange(-r2, r2 + 0.00001, 2.0 * r2 / (gs - 1)),
            )))
            stns.append(TPSSpatialTransformerBlock(res=res,
                                                   target_control_points=target_control_points, grid_size=gs))

        self.stns = nn.Sequential(*stns)
        # TPSSpatialTransformerBlock(res=16, target_control_points=target_control_points, grid_size=10)
    def forward(self, x, alpha=1.):
    # def forward(self, x, alpha=0.5):
        """Standard forward."""
        return self.stns(x)


class RTSpatialTransformerBlock(nn.Module):
    def __init__(self, resolution=1024): # RTSpatialTransformerBlock(resolution=16)
        super().__init__()
        # self.channels = {
        #     4: 512,
        #     8: 512,
        #     16: 512,
        #     32: 512,
        #     64: 512,
        #     128: 256,
        #     256: 128,
        #     512: 64,
        #     1024: 32,
        # }
        self.channels = {
            4: 512,
            8: 512,
            16: 256, # 512,
            32: 512,
            64: 512,
            128: 256,
            256: 128,
            512: 64,
            1024: 32,
        }
        in_channels = self.channels[resolution]
        self.in_channels = in_channels
        self.resolution = resolution
        self.loc_net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5), nn.MaxPool2d(2, stride=2), nn.ReLU(True),
            nn.Conv2d(16, 32, kernel_size=5), nn.MaxPool2d(2, stride=2), nn.ReLU(True)
        )

        self.fc_loc = nn.Sequential(
            nn.Linear(self.get_size(), 32), nn.ReLU(True), nn.Linear(32, 6)
        )
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def get_size(self):
        x = torch.randn([1, self.in_channels, self.resolution, self.resolution])
        b, c, h, w = self.loc_net(x).shape
        return c * h * w

    def forward(self, x):
        xs = self.loc_net(x)
        b, _, _, _ = x.shape
        xs = xs.view(b, -1)
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)

        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, padding_mode='reflection', align_corners=False)
        return x


class RTSpatialTransformer(nn.Module):
    def __init__(self, resolutions: list = None): # resolutions=[16]
        super().__init__()
        if resolutions is None:
            resolutions = [8*(2**i) for i in range(4)]
        self.resolutions = resolutions

        stns = []
        for res in resolutions:
            stns.append(RTSpatialTransformerBlock(resolution=res))

        self.stns = nn.Sequential(*stns)
        # RTSpatialTransformerBlock(resolution=16)
    def forward(self, x):
        """Standard forward."""
        return self.stns(x)


# if __name__ == '__main__':
#     stn = TPSSpatialTransformer(resolutions=[16], grid_size=10)
#     print(stn)
#     print()
#     for name, parameters in stn.named_parameters():
#         print(name, ':', parameters.size())

#     rt_stn = RTSpatialTransformer(resolutions=[16])
#     print(rt_stn)
#     print()
#     for name, parameters in rt_stn.named_parameters():
#         print(name, ':', parameters.size())