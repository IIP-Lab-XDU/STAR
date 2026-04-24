import functools
import torch.nn as nn


from taming.modules.util import ActNorm
import torch

from einops import rearrange

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1 or classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

### img Discriminator
class NLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator as in Pix2Pix
        --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
    """
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images           # 3
            ndf (int)       -- the number of filters in the last conv layer     # 64
            n_layers (int)  -- the number of conv layers in the discriminator   # 3
            norm_layer      -- normalization layer                              # false
            
        """
        super(NLayerDiscriminator, self).__init__()
        if not use_actnorm: # use batchnorm
            norm_layer = nn.BatchNorm2d
        else:
            norm_layer = ActNorm
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func != nn.BatchNorm2d # 如果归一化层是BatchNorm2d，那么不需要偏置
        else:
            use_bias = norm_layer != nn.BatchNorm2d

        kw = 4 # kernel size
        padw = 1 # padding
        # ### TODO！！！
        # kw = 2 # kernel size
        # padw = 1 # padding

        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)] # [b,64,128,128]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            # 卷积层+归一化层+LeakyReLU
            # 增加卷积层的滤波器数量，最多增加到512（ndf * 8）
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]
        ### featDisc
        # 添加卷积层+归一化层+LeakyReLU激活函数
        # ### TODO！！！
        # kw = 2
        # padw = 0
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]
        # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.main = nn.Sequential(*sequence)

    def forward(self, input):
        """Standard forward."""
        return self.main(input)


# patchGAN discriminator
# 实例归一化（IN）作为归一化层用于鉴别器
class InstanceNLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images           # 3
            ndf (int)       -- the number of filters in the last conv layer     # 64
            n_layers (int)  -- the number of conv layers in the discriminator   # 3
            norm_layer      -- normalization layer                              # false
            
        """
        super(InstanceNLayerDiscriminator, self).__init__()

        # if not use_actnorm: # use InstanceNorm
        #     norm_layer = nn.InstanceNorm2d #nn.BatchNorm2d
        # else:
        #     norm_layer = ActNorm

        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)

        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)

    def forward(self, input):
        """Standard forward."""
        return self.model(input)



### feat Discriminator ori
class featDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator as in Pix2Pix
        --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
    """
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images           # 256
            ndf (int)       -- the number of filters in the last conv layer     # 64
            n_layers (int)  -- the number of conv layers in the discriminator   # 0
            norm_layer      -- normalization layer                              # false
            
        """
        super(NLayerDiscriminator, self).__init__()
        if not use_actnorm: # use batchnorm
            norm_layer = nn.BatchNorm2d
        else:
            norm_layer = ActNorm
        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func != nn.BatchNorm2d # 如果归一化层是BatchNorm2d，那么不需要偏置
        else:
            use_bias = norm_layer != nn.BatchNorm2d

        kw = 4 # kernel size
        padw = 1 # padding

        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)] # [b,64,128,128]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            # 卷积层+归一化层+LeakyReLU
            # 增加卷积层的滤波器数量，最多增加到512（ndf * 8）
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]
        ### featDisc
        # 添加卷积层+归一化层+LeakyReLU激活函数
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]
        # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
        sequence += [
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.main = nn.Sequential(*sequence)

    def forward(self, input):
        """Standard forward."""
        return self.main(input)
    

# """ 有一点效果 但仍旧会引入批量style特征 考虑减小感受野试试 """
# class featDiscriminator(nn.Module):
#     """ 输入[B, 256, 16, 16], 改输出通道数为 512-1024-1"""
#     """Defines a PatchGAN discriminator as in Pix2Pix
#         --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
#     """
#     def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
#         """Construct a PatchGAN discriminator
#         Parameters:
#             input_nc (int)  -- the number of channels in input images           # 256
#             ndf (int)       -- the number of filters in the last conv layer     # 64
#             n_layers (int)  -- the number of conv layers in the discriminator   # 0
#             norm_layer      -- normalization layer                              # false
            
#         """
#         super(featDiscriminator, self).__init__()
#         if not use_actnorm: # use batchnorm
#             norm_layer = nn.BatchNorm2d
#         else:
#             norm_layer = ActNorm
#         if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
#             use_bias = norm_layer.func != nn.BatchNorm2d # 如果归一化层是BatchNorm2d，那么不需要偏置
#         else:
#             use_bias = norm_layer != nn.BatchNorm2d

#         kw = 4 # kernel size
#         padw = 1 # padding

#         sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)] # [b,64,128,128]
#         # nf_mult = 1
#         # nf_mult_prev = 1
#         # for n in range(1, n_layers):  # gradually increase the number of filters
#         #     # 卷积层+归一化层+LeakyReLU
#         #     # 增加卷积层的滤波器数量，最多增加到512（ndf * 8）
#         #     nf_mult_prev = nf_mult
#         #     nf_mult = min(2 ** n, 8)
#         #     sequence += [
#         #         nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
#         #         norm_layer(ndf * nf_mult),
#         #         nn.LeakyReLU(0.2, True)
#         #     ]

#         ### featDisc
#         # 添加卷积层+归一化层+LeakyReLU激活函数
#         # nf_mult_prev = nf_mult
#         # nf_mult = min(2 ** n_layers, 8)
#         nf_mult_prev = 1
#         nf_mult = 2
#         sequence += [
#         # sequence = [
#             nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
#             norm_layer(ndf * nf_mult),
#             nn.LeakyReLU(0.2, True)
#         ] # [b,512,15,15]
#         # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
#         sequence += [
#             nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map # [b,1,14,14]
#         self.main = nn.Sequential(*sequence)

#     def forward(self, input):
#         """Standard forward."""
#         return self.main(input)

# class featDiscriminator(nn.Module):
#     """ 输入[B, 256, 16, 16], 改输出通道数为 512-1024-1 kw=3"""
#     """Defines a PatchGAN discriminator as in Pix2Pix
#         --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
#     """
#     def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
#         """Construct a PatchGAN discriminator
#         Parameters:
#             input_nc (int)  -- the number of channels in input images           # 256
#             ndf (int)       -- the number of filters in the last conv layer     # 64
#             n_layers (int)  -- the number of conv layers in the discriminator   # 0
#             norm_layer      -- normalization layer                              # false
            
#         """
#         super(featDiscriminator, self).__init__()
#         if not use_actnorm: # use batchnorm
#             norm_layer = nn.BatchNorm2d
#         else:
#             norm_layer = ActNorm
#         if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
#             use_bias = norm_layer.func != nn.BatchNorm2d # 如果归一化层是BatchNorm2d，那么不需要偏置
#         else:
#             use_bias = norm_layer != nn.BatchNorm2d

#         kw = 3 #4 # kernel size
#         padw = 1 # padding

#         sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)] # [b,64,128,128]
#         # nf_mult = 1
#         # nf_mult_prev = 1
#         # for n in range(1, n_layers):  # gradually increase the number of filters
#         #     # 卷积层+归一化层+LeakyReLU
#         #     # 增加卷积层的滤波器数量，最多增加到512（ndf * 8）
#         #     nf_mult_prev = nf_mult
#         #     nf_mult = min(2 ** n, 8)
#         #     sequence += [
#         #         nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
#         #         norm_layer(ndf * nf_mult),
#         #         nn.LeakyReLU(0.2, True)
#         #     ]

#         ### featDisc
#         # 添加卷积层+归一化层+LeakyReLU激活函数
#         # nf_mult_prev = nf_mult
#         # nf_mult = min(2 ** n_layers, 8)
#         nf_mult_prev = 1
#         nf_mult = 2
#         sequence += [
#         # sequence = [
#             nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
#             norm_layer(ndf * nf_mult),
#             nn.LeakyReLU(0.2, True)
#         ] # [b,512,15,15]
#         # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
#         sequence += [
#             nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map # [b,1,14,14]
#         self.main = nn.Sequential(*sequence)

#     def forward(self, input):
#         """Standard forward."""
#         return self.main(input)

# class featDiscriminator(nn.Module):
#     """ 输入[B, 256, 16, 16], 改输出通道数为 512-1024-1 kw=4,2,2 s=2"""
#     """Defines a PatchGAN discriminator as in Pix2Pix
#         --> see https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/master/models/networks.py
#     """
#     def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False):
#         """Construct a PatchGAN discriminator
#         Parameters:
#             input_nc (int)  -- the number of channels in input images           # 256
#             ndf (int)       -- the number of filters in the last conv layer     # 64
#             n_layers (int)  -- the number of conv layers in the discriminator   # 0
#             norm_layer      -- normalization layer                              # false
            
#         """
#         super(featDiscriminator, self).__init__()
#         if not use_actnorm: # use batchnorm
#             norm_layer = nn.BatchNorm2d
#         else:
#             norm_layer = ActNorm
#         if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
#             use_bias = norm_layer.func != nn.BatchNorm2d # 如果归一化层是BatchNorm2d，那么不需要偏置
#         else:
#             use_bias = norm_layer != nn.BatchNorm2d

#         kw = 4 # kernel size
#         padw = 1 # padding

#         sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)] # [b,64,128,128]
#         # nf_mult = 1
#         # nf_mult_prev = 1
#         # for n in range(1, n_layers):  # gradually increase the number of filters
#         #     # 卷积层+归一化层+LeakyReLU
#         #     # 增加卷积层的滤波器数量，最多增加到512（ndf * 8）
#         #     nf_mult_prev = nf_mult
#         #     nf_mult = min(2 ** n, 8)
#         #     sequence += [
#         #         nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
#         #         norm_layer(ndf * nf_mult),
#         #         nn.LeakyReLU(0.2, True)
#         #     ]

#         ### featDisc
#         # 添加卷积层+归一化层+LeakyReLU激活函数
#         # nf_mult_prev = nf_mult
#         # nf_mult = min(2 ** n_layers, 8)
#         nf_mult_prev = 1
#         nf_mult = 2
#         kw = 2 # kernel size
#         sequence += [
#         # sequence = [
#             nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
#             norm_layer(ndf * nf_mult),
#             nn.LeakyReLU(0.2, True)
#         ] # [b,512,15,15]
#         # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
#         sequence += [
#             nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=2, padding=padw)]  # output 1 channel prediction map # [b,1,14,14]
#         self.main = nn.Sequential(*sequence)

#     def forward(self, input):
#         """Standard forward."""
#         return self.main(input)


# patchGAN discriminator
# 光谱归一化（SN）作为归一化层用于鉴别器
# self.disGB = Discriminator(input_nc=3, ndf=self.ch, n_layers=7).to(self.device) # ch = 64
# self.disLB = Discriminator(input_nc=3, ndf=self.ch, n_layers=5).to(self.device) # ch = 64
class SNDiscriminator(nn.Module):
    """ 
        n_layers = 3
        conv2d(  3,  64, k=4, s=2, p=1)
        conv2d( 64, 128, k=4, s=2, p=1)
        conv2d(128, 256, k=4, s=2, p=1)
        conv2d(256, 512, k=4, s=1, p=1)
        conv2d(512,   1, k=4, s=1, p=1)

        n_layers = 0
        conv2d(256,  64, k=4, s=2, p=1)
        conv2d( 64,  64, k=4, s=1, p=1)
        conv2d( 64,   1, k=4, s=1, p=1)

    """
    # def __init__(self, input_nc, ndf=64, n_layers=5):
    def __init__(self, input_nc, ndf=64, n_layers=3):
        super(SNDiscriminator, self).__init__()
        model = [nn.ReflectionPad2d(1),
                 nn.utils.spectral_norm(
                 nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=0, bias=True)),
                 nn.LeakyReLU(0.2, True)]

        nf_mult = 1
        nf_mult_prev = 1
        # for i in range(1, n_layers - 2):
        for i in range(1, n_layers): # gradually increase the number of filters
            # mult = 2 ** (i - 1)
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** i, 8)
            model += [nn.ReflectionPad2d(1),
                      nn.utils.spectral_norm(
                        nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=0, bias=True)
                        # nn.Conv2d(ndf * mult, ndf * mult * 2, kernel_size=4, stride=2, padding=0, bias=True)
                      ),
                      nn.LeakyReLU(0.2, True)]

        # mult = 2 ** (n_layers - 2 - 1)
        # mult = 2 ** (n_layers - 1)
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        
        model += [nn.ReflectionPad2d(1),
                  nn.utils.spectral_norm(
                    #   nn.Conv2d(ndf * mult, ndf * mult * 2, kernel_size=4, stride=1, padding=0, bias=True)
                      nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=0, bias=True)
                  ),
                  nn.LeakyReLU(0.2, True)]


        # # Class Activation Map
        # mult = 2 ** (n_layers - 2)
        # self.gap_fc = nn.utils.spectral_norm(nn.Linear(ndf * mult, 1, bias=False))
        # self.gmp_fc = nn.utils.spectral_norm(nn.Linear(ndf * mult, 1, bias=False))
        # self.conv1x1 = nn.Conv2d(ndf * mult * 2, ndf * mult, kernel_size=1, stride=1, bias=True)
        # self.leaky_relu = nn.LeakyReLU(0.2, True)

        # self.pad = nn.ReflectionPad2d(1)
        # self.conv = nn.utils.spectral_norm(
        #     nn.Conv2d(ndf * mult, 1, kernel_size=4, stride=1, padding=0, bias=False))

        # Final convolution to get 1 output channel
        model += [nn.ReflectionPad2d(1),
                  nn.utils.spectral_norm(
                    # nn.Conv2d(ndf * mult * 2, 1, kernel_size=4, stride=1, padding=0, bias=False)
                    nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=0, bias=False)
                  )]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        x = self.model(input)

        # gap = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        # gap_logit = self.gap_fc(gap.view(x.shape[0], -1))
        # gap_weight = list(self.gap_fc.parameters())[0]
        # gap = x * gap_weight.unsqueeze(2).unsqueeze(3)

        # gmp = torch.nn.functional.adaptive_max_pool2d(x, 1)
        # gmp_logit = self.gmp_fc(gmp.view(x.shape[0], -1))
        # gmp_weight = list(self.gmp_fc.parameters())[0]
        # gmp = x * gmp_weight.unsqueeze(2).unsqueeze(3)

        # cam_logit = torch.cat([gap_logit, gmp_logit], 1)
        # x = torch.cat([gap, gmp], 1)
        # x = self.leaky_relu(self.conv1x1(x))

        # heatmap = torch.sum(x, dim=1, keepdim=True)

        # x = self.pad(x)
        # out = self.conv(x)

        # return out, cam_logit, heatmap
        return x


# UGATIT discriminator
# self.disGB = Discriminator(input_nc=3, ndf=self.ch, n_layers=7).to(self.device) # ch = 64
# self.disLB = Discriminator(input_nc=3, ndf=self.ch, n_layers=5).to(self.device) # ch = 64
class UGATITDiscriminator(nn.Module):
    def __init__(self, input_nc, ndf=64, n_layers=5):
        super(Discriminator, self).__init__()
        model = [nn.ReflectionPad2d(1),
                 nn.utils.spectral_norm(
                 nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=0, bias=True)),
                 nn.LeakyReLU(0.2, True)]

        for i in range(1, n_layers - 2):
            mult = 2 ** (i - 1)
            model += [nn.ReflectionPad2d(1),
                      nn.utils.spectral_norm(
                      nn.Conv2d(ndf * mult, ndf * mult * 2, kernel_size=4, stride=2, padding=0, bias=True)),
                      nn.LeakyReLU(0.2, True)]

        mult = 2 ** (n_layers - 2 - 1)
        model += [nn.ReflectionPad2d(1),
                  nn.utils.spectral_norm(
                  nn.Conv2d(ndf * mult, ndf * mult * 2, kernel_size=4, stride=1, padding=0, bias=True)),
                  nn.LeakyReLU(0.2, True)]

        # Class Activation Map
        mult = 2 ** (n_layers - 2)
        self.gap_fc = nn.utils.spectral_norm(nn.Linear(ndf * mult, 1, bias=False))
        self.gmp_fc = nn.utils.spectral_norm(nn.Linear(ndf * mult, 1, bias=False))
        self.conv1x1 = nn.Conv2d(ndf * mult * 2, ndf * mult, kernel_size=1, stride=1, bias=True)
        self.leaky_relu = nn.LeakyReLU(0.2, True)

        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.utils.spectral_norm(
            nn.Conv2d(ndf * mult, 1, kernel_size=4, stride=1, padding=0, bias=False))

        self.model = nn.Sequential(*model)

    def forward(self, input):
        x = self.model(input)

        gap = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        gap_logit = self.gap_fc(gap.view(x.shape[0], -1))
        gap_weight = list(self.gap_fc.parameters())[0]
        gap = x * gap_weight.unsqueeze(2).unsqueeze(3)

        gmp = torch.nn.functional.adaptive_max_pool2d(x, 1)
        gmp_logit = self.gmp_fc(gmp.view(x.shape[0], -1))
        gmp_weight = list(self.gmp_fc.parameters())[0]
        gmp = x * gmp_weight.unsqueeze(2).unsqueeze(3)

        cam_logit = torch.cat([gap_logit, gmp_logit], 1)
        x = torch.cat([gap, gmp], 1)
        x = self.leaky_relu(self.conv1x1(x))

        heatmap = torch.sum(x, dim=1, keepdim=True)

        x = self.pad(x)
        out = self.conv(x)

        return out, cam_logit, heatmap



from taming.modules.diffusionmodules.model import Encoder
def load_model(model, pretrained_dict, key):
    model_dict = model.state_dict()
    new_dict = {}
    for k, v in pretrained_dict.items():
        if k.startswith(key):
            new_dict[k[len(key)+1:]] = v
    model.load_state_dict(new_dict)

class EsDiscriminator(nn.Module):
    def __init__(self, embed_dim=256, checkpoint_s = "/data/jyf/C2C/QuantArt/logs/vqgan_cartoon_f16_1024_5epoch.ckpt"):

        super(EsDiscriminator, self).__init__()

        self.encoder_s = Encoder(double_z=False,
                                    z_channels=256,
                                    resolution=256,
                                    in_channels=3,
                                    out_ch=3,
                                    ch=128,
                                    ch_mult=[1,1,2,2,4], # 每个分辨率级别的通道数的倍增因子
                                    num_res_blocks=2,
                                    attn_resolutions=[16],
                                    dropout=0.0)

        # 添加卷积层，将特征映射到一个通道，输出判别器的决策结果
        self.conv = nn.Conv2d(embed_dim, 1, kernel_size=4, stride=1, padding=1)  # output 1 channel prediction map

        ckpt_dec = torch.load(checkpoint_s, map_location='cpu')['state_dict']
        load_model(self.encoder_s, ckpt_dec, 'encoder')

        weights_init(self.conv)

    def forward(self, x):

        quant = self.encoder_s(x)
        out = self.conv(quant)
        return out


####################################################################################
# patchGAN discriminator
# + cls 类似 ACGAN
###  目前最终版 1201
### deformable style

class ClsInstanceNLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False, attr_num = 15):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images           # 3
            ndf (int)       -- the number of filters in the last conv layer     # 64
            n_layers (int)  -- the number of conv layers in the discriminator   # 3
            norm_layer      -- normalization layer                              # false
            
        """
        super(ClsInstanceNLayerDiscriminator, self).__init__()

        # if not use_actnorm: # use InstanceNorm
        #     norm_layer = nn.InstanceNorm2d #nn.BatchNorm2d
        # else:
        #     norm_layer = ActNorm

        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)

        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        self.model = nn.Sequential(*sequence)


        ### discriminator
        self.dis =nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)  # output 1 channel prediction map

        # aux-classifier fc
        # M1
        self.aux_classifier = nn.Linear(ndf * nf_mult * 7 * 7, attr_num)
        # M2
        # inplanes = ndf * nf_mult * 7 * 7
        # self.adatper = nn.Sequential(
        #     nn.Linear(inplanes, inplanes//4), # 64*49, 16*49
        #     nn.GELU(),
        #     nn.Linear(inplanes//4, inplanes)
        # )
        # self.aux_classifier = nn.Linear(inplanes, attr_num)


    def forward(self, input):
        feat = self.model(input) # [B, 64, 7, 7]
        b, c, h, w = feat.shape
        ### discriminator
        dis_feat = self.dis(feat) # [B, 1, 6, 6]

        ### classifier
        feat_flat = feat.view(-1, c*h*w) # [b,64,7,7] -> [b,64*49]
        # M1
        cls_pre = self.aux_classifier(feat_flat) # [b,64*49] -> [b,15]
        # M2
        # feat_flat = feat_flat + self.adatper(feat_flat)
        # cls_pre = self.aux_classifier(feat_flat) # [b,64*49] -> [b,15]

        return dis_feat, cls_pre



####################################################################################
# patchGAN discriminator
# + cls 多分类头 : fc + linear
class CLS_Head(nn.Module):
    def __init__(self, inplanes, planes, drop_rate=0.15):
        super(CLS_Head, self).__init__()
        self.fc = nn.Linear(inplanes, planes)
        self.bn = nn.BatchNorm1d(planes)
        if drop_rate > 0:
            self.dropout = nn.Dropout(drop_rate)
        self.relu = nn.ReLU(inplace=True)
        self.drop_rate = drop_rate
        self.fc2 = nn.Linear(planes, 2)
    def forward(self, x):
        x = self.fc(x)
        x = self.bn(x)
        if self.drop_rate > 0:
            x = self.dropout(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    
# class CLS_Head(nn.Module):
#     def __init__(self, inplanes, planes, drop_rate=0.15):
#         super(CLS_Head, self).__init__()
        
#         # self.adatper = nn.Sequential(
#         #     nn.Linear(inplanes, inplanes//4), # 64,16
#         #     nn.GELU(),
#         #     nn.Linear(inplanes//4, inplanes)
#         # )

#         self.adatper = nn.Sequential(
#             nn.Linear(inplanes, inplanes//2), # 64,32
#             nn.GELU(),
#             nn.Linear(inplanes//2, inplanes)
#         )

#         self.fc = nn.Linear(inplanes, planes)
#         self.bn = nn.BatchNorm1d(planes)
#         if drop_rate > 0:
#             self.dropout = nn.Dropout(drop_rate)
#         self.relu = nn.ReLU(inplace=True)
#         self.drop_rate = drop_rate
#         self.fc2 = nn.Linear(planes, 2)
#     def forward(self, x):
#         feat = self.adatper(x)
#         x = x + feat
#         x = self.fc(x)
#         x = self.bn(x)
#         if self.drop_rate > 0:
#             x = self.dropout(x)
#         x = self.relu(x)
#         x = self.fc2(x)

#         return x


####################################################################################
### 目前效果最佳！！！！！
class MultiClsInstanceNLayerDiscriminator(nn.Module):
    """Defines a PatchGAN discriminator"""
    def __init__(self, input_nc=3, ndf=64, n_layers=3, use_actnorm=False, attr_num = 15):
        """Construct a PatchGAN discriminator
        Parameters:
            input_nc (int)  -- the number of channels in input images           # 3
            ndf (int)       -- the number of filters in the last conv layer     # 64
            n_layers (int)  -- the number of conv layers in the discriminator   # 3
            norm_layer      -- normalization layer                              # false
            
        """
        super(MultiClsInstanceNLayerDiscriminator, self).__init__()

        # if not use_actnorm: # use InstanceNorm
        #     norm_layer = nn.InstanceNorm2d #nn.BatchNorm2d
        # else:
        #     norm_layer = ActNorm

        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)

        if type(norm_layer) == functools.partial:  # no need to use bias as BatchNorm2d has affine parameters
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = 1
        sequence = [nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        self.model = nn.Sequential(*sequence)


        ### discriminator
        self.dis =nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)  # output 1 channel prediction map

        # # aux-classifier fc
        # self.aux_classifier = nn.Linear(ndf * nf_mult * 7 * 7, attr_num)
        # # self.sigmoid = nn.Sigmoid()


        # multi-classifier
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.attr_num = attr_num
        pt_out = ndf * nf_mult
        for i in range(attr_num):
            setattr(self, 'classifier' + str(i).zfill(2),
                    CLS_Head(pt_out, pt_out // 2))


    def forward(self, input):
        feat = self.model(input) # [B, 64, 7, 7]
       
        ### discriminator
        dis_feat = self.dis(feat) # [B, 1, 6, 6]

        ### classifier
        cls_feat = self.avgpool(feat) # [B, 64, 1, 1]
        cls_feat = torch.flatten(cls_feat, 1) # [B, 64]

        cls_pre = []
        for i in range(self.attr_num):
            classifier = getattr(self, 'classifier' + str(i).zfill(2))
            cls_pre.append(classifier(cls_feat))

        return dis_feat, cls_pre

