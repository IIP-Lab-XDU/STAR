import torch
import torch.nn as nn
import torch.nn.functional as F

from taming.modules.losses.lpips import LPIPS
from taming.modules.losses.FocalLoss import FocalLoss # FocalLossLS, focal_loss, BCE_loss

from taming.modules.discriminator.model import NLayerDiscriminator, weights_init, featDiscriminator, SNDiscriminator, InstanceNLayerDiscriminator, ClsInstanceNLayerDiscriminator, MultiClsInstanceNLayerDiscriminator

import clip
from kornia.color import rgb_to_grayscale

from torchviz import make_dot

class DummyLoss(nn.Module):
    def __init__(self):
        super().__init__()


def adopt_weight(weight, global_step, threshold=0, value=0.):
    if global_step < threshold:
        weight = value
    return weight


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss


def vanilla_d_loss(logits_real, logits_fake):
    d_loss = 0.5 * (
        torch.mean(torch.nn.functional.softplus(-logits_real)) +
        torch.mean(torch.nn.functional.softplus(logits_fake)))
    return d_loss


class VQLPIPS_Ref(nn.Module):
    """ L_SGA """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                inputs, reconstructions, # quant_ref, quant_y
                quant, # quant_x
                indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        if quant_identity is not None:
            identity_loss = self.calc_content_loss(quant_identity, inputs)
        else: # none
            identity_loss = None
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + self.style_weight * style_loss
            if identity_loss is not None:
                aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            if identity_loss is not None:
                log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(inputs.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((inputs.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

class VQLPIPS_woRef(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean()
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


class VQLPIPS_woRef_cliploss(nn.Module):
    """ woref feat级 + cliploss """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def clip_loss(self, fake_images, real_images):
        
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, y,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        ###################################################
        clip_loss = self.clip_loss(y, x1)
        ###################################################

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.clip_weight * clip_loss + \
                    self.reverse_weight * reverse_loss
            #   + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

class VQLPIPS_woRef_styleloss(nn.Module):
    """ woref feat级 + styleloss """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=1.0, #style_weight=10.0,
                #  clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        # self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def clip_loss(self, fake_images, real_images):
        
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()
        return clip_loss
    
    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                fake_quant_s,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        ###################################################
        # clip_loss = self.clip_loss(y, x1)
        style_loss = self.calc_style_loss(fake_quant_s, quant_ref)
        ###################################################

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            # aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + self.clip_weight * clip_loss
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + self.style_weight * style_loss
            
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


class VQLPIPS_woRef_cliploss_styleloss(nn.Module):
    """ woref feat级 + cliploss + styleloss """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight= 1.0, #10.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, _ = clip.load("ViT-B/32")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def clip_loss(self, fake_images, real_images):
        
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, y,
                fake_quant_s,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        ###################################################
        clip_loss = self.clip_loss(y, x1)
        style_loss = self.calc_style_loss(fake_quant_s, quant_ref)
        ###################################################

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + self.clip_weight * clip_loss + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



class VQLPIPS_woRef_kl(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                     self.align_weight * kl_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/kl_loss".format(split): kl_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


class VQLPIPS_woRef_kl_cliploss(nn.Module):
    """ woref feat级 - reverse loss """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 align_weight = 1.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.align_loss = align_weight
        self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional
        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, _ = clip.load("ViT-B/32")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def clip_loss(self, fake_images, real_images):
        
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                kl_loss,
                x1, y,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        ###################################################
        clip_loss = self.clip_loss(y, x1)
        ###################################################
            
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.codebook1_weight * codebook1_loss.mean() + \
                     self.align_loss * kl_loss + self.clip_weight * clip_loss + self.reverse_weight * reverse_loss 
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/kl_loss".format(split): kl_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


########################################### 0417 ##############################################

# + dualatten + align loss 
# + Reverse loss + codebook loss 
# + gloss + discloss (feat级别)
### 原 VQLPIPS_woRef_attr
class VQLPIPS_align_feat(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None,
                
                ):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        align_loss = kl_loss
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                    self.align_weight * align_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss,
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


# + dualatten + align loss 
# + clip loss + style loss
# + Reverse loss + codebook loss 
# + gloss + discloss (img级别)（y & x2 灰度图）

class VQLPIPS_align_grayDis_clip_style(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             self.style_weight * style_loss + self.clip_weight * clip_loss + \
             self.align_weight * align_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



# + dualatten + align loss 
# + clip loss
# + Reverse loss + codebook loss 
# + gloss + discloss (img级别)（y & x2 灰度图）

class VQLPIPS_align_grayDis_clip(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             + self.clip_weight * clip_loss + self.align_weight * align_loss
            # self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


""" 用 """
# + dualatten + align loss 
# + clip loss
# + Reverse loss + codebook loss 
# + gloss + discloss (feat级别)

class VQLPIPS_align_featDis_clip(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.align_weight = align_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             + self.clip_weight * clip_loss + self.align_weight * align_loss
            # self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


### TODO
### + attr
### + attribute classification loss
class VQLPIPS_woRef_attr_cls(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 attr_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.attr_weight = attr_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None,
                
                ):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        attr_loss = kl_loss
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                    self.attr_weight * attr_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/attr_loss".format(split): attr_loss,
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


#########################################################################################

### !!! 目前最佳 !!!
# + dualatten + dcn
# + clip loss + style loss
# + Reverse loss + codebook loss 
# + gloss + discloss (img级别)（y & x2 灰度图）

class VQLPIPS_grayDis_clip_style(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             self.style_weight * style_loss + self.clip_weight * clip_loss # + \
            #  self.align_weight * align_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

# + dualatten+dcn
# + clip loss + style loss(quant_y & quant_s)
# + Reverse loss + codebook loss
# + gloss + discloss (feat级别)（quant_y & quant_s）
class VQLPIPS_featDis_clip_style(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat(reconstructions.contiguous(), cond), dim=1)
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             self.style_weight * style_loss + self.clip_weight * clip_loss # + \
            #  self.align_weight * align_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat(quant_ref.contiguous().detach(), cond), dim=1)
                logits_fake = self.discriminator(torch.cat(reconstructions.contiguous().detach(), cond), dim=1)

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



#########################################################################################

class VQLPIPS_grayDis_clip_stylefeat(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        style_loss = self.calc_style_loss(reconstructions, quant_ref) + self.calc_style_loss(transfer_y, quant_ref) 

        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             self.style_weight * style_loss + self.clip_weight * clip_loss # + \
            #  self.align_weight * align_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


### 方向变形损失
class VQLPIPS_grayDis_clip_style_cross(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.align_weight = align_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def cross_loss(self, quant_x, quant_s, transfer_y):
        # for cross-domain loss (cross)
        # ref_src_feat = splice.calculate_features(real_image, mode=mode_cross, layers=vit_layer_id_cross)
        # ref_tgt_feat = splice.calculate_features(style_image, mode=mode_cross, layers=vit_layer_id_cross)
        # ref_src_feat /= ref_src_feat.norm(dim=[1, 2], keepdim=True)
        # ref_tgt_feat /= ref_tgt_feat.norm(dim=[1, 2], keepdim=True)
        # d_ref = ref_tgt_feat - ref_src_feat
        # d_ref_norm = d_ref / d_ref.norm(dim=[1, 2], keepdim=True)
        # d_ref_norm = d_ref_norm.repeat(args.batch, 1, 1)
                
        # d_sam = sam_tgt_feat - sam_src_feat
        # d_sam_norm = d_sam / d_sam.norm(dim=[1, 2], keepdim=True)

        # cross_loss = (1 - F.cosine_similarity(
        #     d_sam_norm.view(args.batch, -1), d_ref_norm.view(args.batch, -1)).mean()) * args.a2b_wt
        b,c,h,w = quant_x.size()
        d_ref = quant_x - quant_s
        ref_norm = d_ref.norm(dim=1, keepdim=True) # [b, 256, 16, 16]
        d_ref_norm = d_ref / ref_norm

        d_w = quant_x - transfer_y
        w_norm = d_w.norm(dim=1, keepdim=True) # [b, 256, 16, 16]
        d_w_norm = d_w / w_norm
        cross_loss = (1 - F.cosine_similarity(
            d_w_norm.view(b, -1), d_ref_norm.view(b, -1)).mean())

        return cross_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        style_loss = self.cross_loss(quant, quant_ref, transfer_y)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # align_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
             self.style_weight * style_loss + self.clip_weight * clip_loss # + \
            #  self.align_weight * align_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/align_loss".format(split): align_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log




class VQLPIPS_woRef_attr_clip(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 attr_weight = 1.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.attr_weight = attr_weight
        self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def clip_loss(self, fake_images, real_images):
        
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss


    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, y,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None,
                
                ):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        attr_loss = kl_loss
        clip_loss = self.clip_loss(y, x1)
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                    self.attr_weight * attr_loss + self.clip_weight * clip_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/attr_loss".format(split): attr_loss,
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



class VQLPIPS_woRef_attr_imgloss(nn.Module):
    """ woref img级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 attr_weight = 1.0,
                 perceptual_weight=1.0, 
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.attr_weight = attr_weight

        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, y, x2,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None,
                
                ):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)

        # p_loss = self.perceptual_loss(x1.contiguous(), y.contiguous())
        # p_loss = torch.mean(p_loss)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        attr_loss = kl_loss
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(y.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((y.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                    self.attr_weight * attr_loss + self.perceptual_weight * p_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/perceptual_loss".format(split): p_loss.detach().mean(),
                   "{}/attr_loss".format(split): attr_loss,
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(x2.contiguous().detach())
                logits_fake = self.discriminator(y.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((x2.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((y.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log




class VQLPIPS_woRef_attr_imgloss_grayDis(nn.Module):
    """ woref img级 """
    """ 灰度图输入鉴别器 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 attr_weight = 1.0,
                 perceptual_weight=1.0, 
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.attr_weight = attr_weight

        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, y, x2,
                kl_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None,
                
                ):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)

        # p_loss = self.perceptual_loss(x1.contiguous(), y.contiguous())
        # p_loss = torch.mean(p_loss)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None

        attr_loss = kl_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + \
                    self.attr_weight * attr_loss # + self.perceptual_weight * p_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/perceptual_loss".format(split): p_loss.detach().mean(),
                   "{}/attr_loss".format(split): attr_loss,
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(rgb_to_grayscale(x2).repeat(1, 3, 1, 1).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).repeat(1, 3, 1, 1).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



class VQLPIPS_woRef_re(nn.Module):
    """ woref feat级 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0, reverse_weight=1.0,
                 style_weight=10.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        self.codebook2_weight = codebook2_weight # 1.0 实际没有使用到
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels, # 256
                                                 n_layers=disc_num_layers, # 0
                                                 use_actnorm=use_actnorm, # False
                                                 ndf=disc_ndf # 64
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)

    def forward(self, 
                codebook1_loss, 
                # inputs, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean()
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


#########################################################################################
### 0428 TODO

### !!! 目前最佳 !!!
" img gray disc " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (img gray y & x2)
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_grayDis_clip(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



" feat disc ##减小感受野 " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss 
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
### 注：需切换 vqperceptual_dualattn.VQLPIPS_featDis_clip 中的 style loss 方式
class VQLPIPS_featDis_clip(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight

        # self.discriminator = featDiscriminator(input_nc=disc_in_channels,
        #                                          n_layers=disc_num_layers,
        #                                          use_actnorm=use_actnorm,
        #                                          ndf=disc_ndf
        #                                          ).apply(weights_init)
        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):
        
        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat(reconstructions.contiguous(), cond), dim=1)
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss + \
            + self.clip_weight * clip_loss #+ \
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat(quant_ref.contiguous().detach(), cond), dim=1)
                logits_fake = self.discriminator(torch.cat(reconstructions.contiguous().detach(), cond), dim=1)

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log



" img gray disc + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (img gray y & x2)
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_grayDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

" feat disc + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_featDis_ori_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" feat disc 减小感受野 + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_featDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = featDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        
        # self.discriminator = NLayerDiscriminator(input_nc=disc_in_channels,
        #                                          n_layers=disc_num_layers,
        #                                          use_actnorm=use_actnorm,
        #                                          ndf=disc_ndf
        #                                          ).apply(weights_init)

        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                   "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" SN feat disc + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (SNfeat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_SNfeatDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = SNDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                #  use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" SN img gray disc + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (SN img gray y & x2)
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_SNgrayDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = SNDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                #  use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" IN img gray disc + stn warp reg loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (img gray y & x2)
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
### 注：需切换 vqperceptual_dualattn.VQLPIPS_grayDis_clip 中的 style loss 方式
class VQLPIPS_INgrayDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

" IN feat disc + stn warp reg loss " # [MiB]
""" 目前最佳0507 """
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
class VQLPIPS_INfeatDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" IN feat disc + stn warp reg loss + align" # [MiB]
""" 用！！！！！！！ """
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
class VQLPIPS_INfeatDis_clip_warp_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
        align_loss = loss_ita_p + loss_ita_s + dist_loss
        # align_loss = 0.1 * (loss_ita_p + loss_ita_s) + dist_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss + self.align_weight * align_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss,
                   "{}/loss_ita_p".format(split): loss_ita_p,
                   "{}/loss_ita_s".format(split): loss_ita_s,
                   "{}/dist_loss".format(split): dist_loss,
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


" IN feat disc + stn warp reg loss + align + cls" # [MiB]
class VQLPIPS_INfeatDis_clip_warp_align_cls(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                cls_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
        # align_loss = loss_ita_p + loss_ita_s + dist_loss

        cls_loss = cls_loss

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss+ \
            + self.align_weight * align_loss + self.cls_weight * cls_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss,
                   "{}/align_loss".format(split): align_loss,
                   "{}/loss_ita_p".format(split): loss_ita_p,
                   "{}/loss_ita_s".format(split): loss_ita_s,
                   "{}/dist_loss".format(split): dist_loss,
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log




class TVLoss(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(TVLoss,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:,:,1:,:])
        count_w = self._tensor_size(x[:,:,:,1:])
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

    def _tensor_size(self,t):
        return t.size()[1]*t.size()[2]*t.size()[3]

" IN feat disc + stn warp reg loss + align + TV loss " # [MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
# + warp loss
class VQLPIPS_INfeatDis_clip_warp_align_tv(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 TVLoss_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.TVLoss_weight = TVLoss_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def _tensor_size(self,t):
        return t.size()[1]*t.size()[2]*t.size()[3]
    
    def tv_loss(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self._tensor_size(x[:,:,1:,:])
        count_w = self._tensor_size(x[:,:,:,1:])
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()

        return 2*(h_tv/count_h+w_tv/count_w)/batch_size

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
        # align_loss = loss_ita_p + loss_ita_s + dist_loss

        tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss+ \
            + self.align_weight * align_loss + self.TVLoss_weight * tv_loss
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/tv_loss".format(split): tv_loss,
                   "{}/align_loss".format(split): align_loss,
                   "{}/loss_ita_p".format(split): loss_ita_p,
                   "{}/loss_ita_s".format(split): loss_ita_s,
                   "{}/dist_loss".format(split): dist_loss,
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


#################################################################################################
""" 0520 目前效果最佳 """
" CLS IN feat disc + stn warp reg loss + align" # [18550MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_ClsINfeatDis_clip_warp_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight

        self.discriminator = ClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        self.cls_loss = nn.BCEWithLogitsLoss()

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)


        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                # cls_loss = torch.tensor(self.discriminator_weight) 
                cls_loss = torch.tensor(0.)
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1) # 二进制交叉熵损失
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ### cls loss
            if split=="val": # 测试
                # real_cls_loss = d_loss.new_zeros(d_loss.size())
                # fake_cls_loss = d_loss.new_zeros(d_loss.size())
                # cls_loss = d_loss.new_zeros(d_loss.size())

                real_cls_loss = torch.tensor(0.)
                fake_cls_loss = torch.tensor(0.)
                cls_loss = torch.tensor(0.)
            else:
                real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                cls_loss = real_cls_loss + fake_cls_loss

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            loss = disc_factor * (d_loss + cls_loss)

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                   "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                   "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log


" Multi-CLS IN feat disc + stn warp reg loss + align + focal loss " 
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_MultiClsINfeatDis_clip_warp_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight

        self.discriminator = MultiClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        # self.cls_loss = nn.BCEWithLogitsLoss()
        self.focal_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def cls_loss(self, preds, labels):
        # # pred: list(15* [B, 2])
        # # labels: [B, 15]
        # loss = []
        # labels = labels.long()
        # for j in range(len(preds)): 
        #     label = labels[:, j] # [8]
        #     focal_loss = self.focal_loss(preds[j], label)
        #     loss.append(focal_loss) # list(15* [])
            
        # loss_avg = sum(loss) / len(loss)

        ### 加大 眼镜、山羊胡子、鬓角、胡子的属性权重
        # Bald Eyeglasses Arched_Eyebrows Black_Hair Blond_Hair / Brown_Hair Bushy_Eyebrows Goatee Gray_Hair Straight_Hair / Sideburns Pale_Skin Oval_Face Mustache Wavy_Hair
        loss = []
        weights = [1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1]  # 15个损失值，其中位置2,8,11和14的权重是10，其余的是1
        labels = labels.long()
        for j in range(len(preds)): 
            label = labels[:, j]  # 获取对应位置的标签 # [8]
            focal_loss = self.focal_loss(preds[j], label)
            weighted_loss = focal_loss * weights[j]  # 将损失与相应的权重相乘
            loss.append(weighted_loss)

        # 计算加权平均损失
        total_weight = sum(weights)
        loss_avg = sum(loss) / total_weight

        return loss_avg

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)


        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                # cls_loss = align_loss.new_zeros(align_loss.size())
                cls_loss = torch.tensor(0.)
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1)
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ### cls loss
            if split=="val": # 测试
                # real_cls_loss = d_loss.new_zeros(d_loss.size())
                # fake_cls_loss = d_loss.new_zeros(d_loss.size())
                # cls_loss = d_loss.new_zeros(d_loss.size())
                real_cls_loss = torch.tensor(0.)
                fake_cls_loss = torch.tensor(0.)
                cls_loss = torch.tensor(0.)
            else:
                real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                cls_loss = real_cls_loss + fake_cls_loss
                

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            loss = disc_factor * (d_loss + cls_loss)

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                   "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                   "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log



#################################################################################################
#################################################################################################

" CLS IN feat disc + stn warp reg loss + align + tv " # [MiB]
" 0527 目前最佳!!!!! "
###  目前最终版 1201
### deformable style

# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_ClsINfeatDis_clip_warp_align_tv(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 tv_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight
        self.tv_weight = tv_weight

        self.discriminator = ClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                #  attr_num = 7
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        self.cls_loss = nn.BCEWithLogitsLoss()
        # self.cls_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)
        # self.cls_loss = FocalLossLS(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, reduction='mean', ls=0)
        # self.cls_loss = focal_loss(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, num_classes=15)
        # self.cls_loss = FocalLoss(gamma=2, weight=None)



    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()
    
    def tv_loss(self, y):
        # Total Variation Loss
        b, c, h, w = y.size()
        tv_h = torch.abs(y[:,:,1:,:] - y[:,:,:-1,:]).sum()
        tv_w = torch.abs(y[:,:,:,1:] - y[:,:,:,:-1]).sum()
        return (tv_h + tv_w) / (b * c * h * w)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                cls_loss = align_loss.new_zeros(align_loss.size())
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1) # 二进制交叉熵损失
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss + self.tv_weight * tv_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss + align loss + cls loss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/tv_loss".format(split): tv_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ## cls loss
            if split=="val": # 测试
                real_cls_loss = d_loss.new_zeros(d_loss.size())
                fake_cls_loss = d_loss.new_zeros(d_loss.size())
                cls_loss = d_loss.new_zeros(d_loss.size())
            else:
                real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                cls_loss = 0.5 * (real_cls_loss + fake_cls_loss)

            # if split=="val": # 测试
            #     cls_loss = d_loss.new_zeros(d_loss.size())
            # else:
            #     cls_loss = self.cls_loss(fake_cls_pre, anno_label1) # 二进制交叉熵损失

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            # loss = disc_factor * (d_loss + cls_loss)
            loss = disc_factor * d_loss + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                #    "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                #    "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log


" IN feat disc + stn warp reg loss + align " # [MiB]
" 0527 目前最佳!!!!! "
###  目前最终版 1201
### normal style

# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_dualattn_STN_FeatDisc_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                 align_weight = 1.0,
                #  cls_weight = 1.0,
                #  tv_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        # self.cls_weight = cls_weight
        # self.tv_weight = tv_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                #  attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        # self.cls_loss = nn.BCEWithLogitsLoss()
        # self.cls_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)
        # self.cls_loss = FocalLossLS(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, reduction='mean', ls=0)
        # self.cls_loss = focal_loss(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, num_classes=15)
        # self.cls_loss = FocalLoss(gamma=2, weight=None)



    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()
    
    # def tv_loss(self, y):
    #     # Total Variation Loss
    #     b, c, h, w = y.size()
    #     tv_h = torch.abs(y[:,:,1:,:] - y[:,:,:-1,:]).sum()
    #     tv_w = torch.abs(y[:,:,:,1:] - y[:,:,:,:-1]).sum()
    #     return (tv_h + tv_w) / (b * c * h * w)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                # anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        # tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            # ### cls loss
            # if split=="val": # 测试
            #     cls_loss = align_loss.new_zeros(align_loss.size())
            # else:
            #     cls_loss = self.cls_loss(cls_pre, anno_label1) # 二进制交叉熵损失
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss # + self.tv_weight * tv_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss + align loss + cls loss
            loss = aeloss + d_weight * disc_factor * g_loss + self.align_weight * align_loss
            # + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                #    "{}/tv_loss".format(split): tv_loss.detach().mean(),
                #    "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            # ## cls loss
            # if split=="val": # 测试
            #     real_cls_loss = d_loss.new_zeros(d_loss.size())
            #     fake_cls_loss = d_loss.new_zeros(d_loss.size())
            #     cls_loss = d_loss.new_zeros(d_loss.size())
            # else:
            #     real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
            #     fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
            #     cls_loss = 0.5 * (real_cls_loss + fake_cls_loss)

            # if split=="val": # 测试
            #     cls_loss = d_loss.new_zeros(d_loss.size())
            # else:
            #     cls_loss = self.cls_loss(fake_cls_pre, anno_label1) # 二进制交叉熵损失

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            # loss = disc_factor * (d_loss + cls_loss)
            loss = disc_factor * d_loss # + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                #    "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                #    "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                #    "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log

" IN feat disc + align " # [MiB]
" 0527 目前最佳!!!!! "
###  目前最终版 1201
### normal style v3

# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_dualattn_noSTN_FeatDisc_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                #  warp_weight = 1.0,
                 align_weight = 1.0,
                #  cls_weight = 1.0,
                #  tv_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.warp_weight = warp_weight
        self.align_weight = align_weight
        # self.cls_weight = cls_weight
        # self.tv_weight = tv_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                #  attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        # self.cls_loss = nn.BCEWithLogitsLoss()
        # self.cls_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)
        # self.cls_loss = FocalLossLS(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, reduction='mean', ls=0)
        # self.cls_loss = focal_loss(alpha=[1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1], gamma=2, num_classes=15)
        # self.cls_loss = FocalLoss(gamma=2, weight=None)



    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    # def warp_reg_loss(self, warp_flow):
    #     # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
    #     # 光流预测算法中常用的一种正则化技术
    #     dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
    #     dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
    #     return (dx_reg + dy_reg).sum()
    
    # def tv_loss(self, y):
    #     # Total Variation Loss
    #     b, c, h, w = y.size()
    #     tv_h = torch.abs(y[:,:,1:,:] - y[:,:,:-1,:]).sum()
    #     tv_w = torch.abs(y[:,:,:,1:] - y[:,:,:,:-1]).sum()
    #     return (tv_h + tv_w) / (b * c * h * w)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # flow,
                loss_ita_p, loss_ita_s, dist_loss,
                # anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        # warp_loss = self.warp_reg_loss(flow)

        # tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            # ### cls loss
            # if split=="val": # 测试
            #     cls_loss = align_loss.new_zeros(align_loss.size())
            # else:
            #     cls_loss = self.cls_loss(cls_pre, anno_label1) # 二进制交叉熵损失
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss # + self.align_weight * align_loss # + \
            # + self.warp_weight * warp_loss # + self.tv_weight * tv_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss + align loss + cls loss
            loss = aeloss + d_weight * disc_factor * g_loss + self.align_weight * align_loss
            # + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                #    "{}/warp_loss".format(split): warp_loss.detach().mean(),
                #    "{}/tv_loss".format(split): tv_loss.detach().mean(),
                #    "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            # ## cls loss
            # if split=="val": # 测试
            #     real_cls_loss = d_loss.new_zeros(d_loss.size())
            #     fake_cls_loss = d_loss.new_zeros(d_loss.size())
            #     cls_loss = d_loss.new_zeros(d_loss.size())
            # else:
            #     real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
            #     fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
            #     cls_loss = 0.5 * (real_cls_loss + fake_cls_loss)

            # if split=="val": # 测试
            #     cls_loss = d_loss.new_zeros(d_loss.size())
            # else:
            #     cls_loss = self.cls_loss(fake_cls_pre, anno_label1) # 二进制交叉熵损失

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            # loss = disc_factor * (d_loss + cls_loss)
            loss = disc_factor * d_loss # + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                #    "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                #    "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                #    "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log


#################################################################################
" Multi-CLS IN feat disc + stn warp reg loss + align + focal loss + tv " 
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_MultiClsINfeatDis_clip_warp_align_tv(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 tv_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight
        self.tv_weight = tv_weight

        self.discriminator = MultiClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        # self.cls_loss = nn.BCEWithLogitsLoss()
        self.focal_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def cls_loss(self, preds, labels):
        # pred: list(15* [B, 2])
        # labels: [B, 15]
        loss = []
        labels = labels.long()
        for j in range(len(preds)): 
            label = labels[:, j] # [8]
            focal_loss = self.focal_loss(preds[j], label)
            loss.append(focal_loss) # list(15* [])
            
        loss_avg = sum(loss) / len(loss)

        # ### 加大 眼镜、山羊胡子、鬓角、胡子的属性权重
        # # Bald Eyeglasses Arched_Eyebrows Black_Hair Blond_Hair / Brown_Hair Bushy_Eyebrows Goatee Gray_Hair Straight_Hair / Sideburns Pale_Skin Oval_Face Mustache Wavy_Hair
        # loss = []
        # weights = [1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1]  # 15个损失值，其中位置2,8,11和14的权重是10，其余的是1
        # labels = labels.long()
        # for j in range(len(preds)): 
        #     label = labels[:, j]  # 获取对应位置的标签 # [8]
        #     focal_loss = self.focal_loss(preds[j], label)
        #     weighted_loss = focal_loss * weights[j]  # 将损失与相应的权重相乘
        #     loss.append(weighted_loss)

        # # 计算加权平均损失
        # total_weight = sum(weights)
        # loss_avg = sum(loss) / total_weight

        return loss_avg

    def tv_loss(self, y):
        # Total Variation Loss
        b, c, h, w = y.size()
        tv_h = torch.abs(y[:,:,1:,:] - y[:,:,:-1,:]).sum()
        tv_w = torch.abs(y[:,:,:,1:] - y[:,:,:,:-1]).sum()
        return (tv_h + tv_w) / (b * c * h * w)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)

        tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                # cls_loss = align_loss.new_zeros(align_loss.size())
                cls_loss = torch.tensor(0.)
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1)
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss + self.tv_weight * tv_loss

            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/tv_loss".format(split): tv_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ### cls loss
            if split=="val": # 测试
                # real_cls_loss = d_loss.new_zeros(d_loss.size())
                # fake_cls_loss = d_loss.new_zeros(d_loss.size())
                # cls_loss = d_loss.new_zeros(d_loss.size())
                # real_cls_loss = torch.tensor(0.)
                # fake_cls_loss = torch.tensor(0.)
                cls_loss = torch.tensor(0.)
            else:
                # real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                # fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                # cls_loss = real_cls_loss + fake_cls_loss
                cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            # loss = disc_factor * (d_loss + cls_loss)
            loss = disc_factor * d_loss + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                #    "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                #    "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log


" Multi-CLS IN feat disc + align + focal loss + tv " 
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_MultiClsINfeatDis_clip_align_tv(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                #  warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                 cls_weight = 1.0,
                 tv_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.warp_weight = warp_weight
        self.align_weight = align_weight
        self.cls_weight = cls_weight
        self.tv_weight = tv_weight

        self.discriminator = MultiClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        # self.cls_loss = nn.BCEWithLogitsLoss()
        self.focal_loss = FocalLossLS(alpha=0.25, gamma=3, reduction='mean', ls=0)

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def cls_loss(self, preds, labels):
        # pred: list(15* [B, 2])
        # labels: [B, 15]
        loss = []
        labels = labels.long()
        for j in range(len(preds)): 
            label = labels[:, j] # [8]
            focal_loss = self.focal_loss(preds[j], label)
            loss.append(focal_loss) # list(15* [])
            
        loss_avg = sum(loss) / len(loss)

        # ### 加大 眼镜、山羊胡子、鬓角、胡子的属性权重
        # # Bald Eyeglasses Arched_Eyebrows Black_Hair Blond_Hair / Brown_Hair Bushy_Eyebrows Goatee Gray_Hair Straight_Hair / Sideburns Pale_Skin Oval_Face Mustache Wavy_Hair
        # loss = []
        # weights = [1, 10, 1, 1, 1, 1, 1, 10, 1, 1, 10, 1, 1, 10, 1]  # 15个损失值，其中位置2,8,11和14的权重是10，其余的是1
        # labels = labels.long()
        # for j in range(len(preds)): 
        #     label = labels[:, j]  # 获取对应位置的标签 # [8]
        #     focal_loss = self.focal_loss(preds[j], label)
        #     weighted_loss = focal_loss * weights[j]  # 将损失与相应的权重相乘
        #     loss.append(weighted_loss)

        # # 计算加权平均损失
        # total_weight = sum(weights)
        # loss_avg = sum(loss) / total_weight

        return loss_avg

    def tv_loss(self, y):
        # Total Variation Loss
        b, c, h, w = y.size()
        tv_h = torch.abs(y[:,:,1:,:] - y[:,:,:-1,:]).sum()
        tv_w = torch.abs(y[:,:,:,1:] - y[:,:,:,:-1]).sum()
        return (tv_h + tv_w) / (b * c * h * w)

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # flow,
                loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        # warp_loss = self.warp_reg_loss(flow)

        tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                # cls_loss = align_loss.new_zeros(align_loss.size())
                cls_loss = torch.tensor(0.)
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1)
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.tv_weight * tv_loss
            # + self.warp_weight * warp_loss 

            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                #    "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/tv_loss".format(split): tv_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   "{}/align_loss".format(split): align_loss.detach().mean(),
                   "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                   "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                   "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ### cls loss
            if split=="val": # 测试
                # real_cls_loss = d_loss.new_zeros(d_loss.size())
                # fake_cls_loss = d_loss.new_zeros(d_loss.size())
                # cls_loss = d_loss.new_zeros(d_loss.size())
                # real_cls_loss = torch.tensor(0.)
                # fake_cls_loss = torch.tensor(0.)
                cls_loss = torch.tensor(0.)
            else:
                # real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                # fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                # cls_loss = real_cls_loss + fake_cls_loss
                cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            # loss = disc_factor * (d_loss + cls_loss)
            loss = disc_factor * d_loss + self.cls_weight * cls_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                #    "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                #    "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log

#################################################################################################
#################################################################################################
" CLS IN feat disc + stn warp reg loss " # [18550MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_ClsINfeatDis_clip_warp(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                #  align_weight = 1.0,
                 cls_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        # self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        # self.align_weight = align_weight
        self.cls_weight = cls_weight

        self.discriminator = ClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        self.cls_loss = nn.BCEWithLogitsLoss()

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        ### warp reg loss : regularize the TPS warping field to be smooth
        warp_loss = self.warp_reg_loss(flow)


        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake, cls_pre = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake, cls_pre = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)

            ### align loss
            # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
            # align_loss = loss_ita_p + loss_ita_s + dist_loss

            ### cls loss
            if split=="val": # 测试
                cls_loss = clip_loss.new_zeros(clip_loss.size())
            else:
                cls_loss = self.cls_loss(cls_pre, anno_label1) # 二进制交叉熵损失
            
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.warp_weight * warp_loss
            
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            # if diff_identity is not None:
            #     aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss + self.cls_weight * cls_loss 
            # + self.align_weight * align_loss

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                   "{}/warp_loss".format(split): warp_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                #    "{}/align_loss".format(split): align_loss.detach().mean(),
                #    "{}/loss_ita_p".format(split): loss_ita_p.detach().mean(),
                #    "{}/loss_ita_s".format(split): loss_ita_s.detach().mean(),
                #    "{}/dist_loss".format(split): dist_loss.detach().mean(),
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()

            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real, real_cls_pre = self.discriminator(quant_ref.contiguous().detach())
                logits_fake, fake_cls_pre = self.discriminator(reconstructions.contiguous().detach())

            else:
                logits_real, real_cls_pre = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake, fake_cls_pre = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            ### disc_loss
            d_loss = self.disc_loss(logits_real, logits_fake)
        
            ### cls loss
            if split=="val": # 测试
                real_cls_loss = d_loss.new_zeros(d_loss.size())
                fake_cls_loss = d_loss.new_zeros(d_loss.size())
                cls_loss = d_loss.new_zeros(d_loss.size())
            else:
                real_cls_loss = self.cls_loss(real_cls_pre, anno_label2)
                fake_cls_loss = self.cls_loss(fake_cls_pre, anno_label1)
                cls_loss = real_cls_loss + fake_cls_loss

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0

            loss = disc_factor * (d_loss + cls_loss)

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean(),
                   "{}/real_cls_loss".format(split): real_cls_loss.detach().mean(),
                   "{}/fake_cls_loss".format(split): fake_cls_loss.detach().mean(),
                   "{}/cls_loss".format(split): cls_loss.detach().mean(),
                   }
            return loss, log

" CLS IN feat disc + stn warp reg loss + style loss(SGA)" # [18550MiB]
# + dualatten
# + clip loss + Reverse loss + codebook loss
# ++ gloss + discloss (feat quant_y & quant_s）
# + warp loss
class VQLPIPS_ClsINfeatDis_clip_warp_style(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                 warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                #  align_weight = 1.0,
                 cls_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        self.warp_weight = warp_weight
        # self.align_weight = align_weight
        self.cls_weight = cls_weight

        self.discriminator = ClsInstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf,
                                                 attr_num = 15
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

        ### cls loss
        self.cls_loss = nn.BCEWithLogitsLoss()

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss是需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    def warp_reg_loss(self, warp_flow):
        # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
        # 光流预测算法中常用的一种正则化技术
        dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
        dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
        return (dx_reg + dy_reg).sum()

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                flow,
                # loss_ita_p, loss_ita_s, dist_loss,
                anno_label1, anno_label2,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        
        if mapped_reconstructions is None: # 运行这行
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            


class VQLPIPS_INfeatDis_clip_align(nn.Module):
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 clip_weight = 1.0,
                #  warp_weight = 1.0,
                #  align_weight = 0.1,
                #  align_weight = 0.5,
                 align_weight = 1.0,
                #  TVLoss_weight = 1.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight # 10.0
        # self.codebook2_weight = codebook2_weight
        self.reverse_weight = reverse_weight
        self.style_weight = style_weight
        self.clip_weight = clip_weight
        # self.warp_weight = warp_weight
        self.align_weight = align_weight
        # self.TVLoss_weight = TVLoss_weight

        self.discriminator = InstanceNLayerDiscriminator(input_nc=disc_in_channels,
                                                 n_layers=disc_num_layers,
                                                 use_actnorm=use_actnorm,
                                                 ndf=disc_ndf
                                                 ).apply(weights_init)
        self.discriminator_iter_start = disc_start
        if disc_loss == "hinge":
            self.disc_loss = hinge_d_loss
        elif disc_loss == "vanilla":
            self.disc_loss = vanilla_d_loss
        else:
            raise ValueError(f"Unknown GAN loss '{disc_loss}'.")
        print(f"VQLPIPSWithDiscriminator running with {disc_loss} loss.")
        self.G_step = G_step
        self.disc_factor = disc_factor
        self.discriminator_weight = disc_weight
        self.disc_conditional = disc_conditional

        ### clip loss
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.clip_model, _ = clip.load("ViT-B/32")
        self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

    def calculate_adaptive_weight(self, nll_loss, g_loss, last_layer=None):
        """ 计算自适应的权重，通过计算生成器和鉴别器梯度的比率来实现 """
        if last_layer is not None:
            nll_grads = torch.autograd.grad(nll_loss, last_layer, retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        else:
            nll_grads = torch.autograd.grad(nll_loss, self.last_layer[0], retain_graph=True)[0]
            g_grads = torch.autograd.grad(g_loss, self.last_layer[0], retain_graph=True)[0]

        d_weight = torch.norm(nll_grads) / (torch.norm(g_grads) + 1e-4)
        d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
        d_weight = d_weight * self.discriminator_weight
        return d_weight
    
    def calc_mean_std(self, feat, eps=1e-5):
        """ 计算特征图的均值和标准差 style loss需用到 """
        # eps is a small value added to the variance to avoid divide-by-zero.
        size = feat.size()
        assert (len(size) == 4)
        N, C = size[:2]
        feat_var = feat.view(N, C, -1).var(dim=2) + eps
        feat_std = feat_var.sqrt().view(N, C, 1, 1)
        feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
        return feat_mean, feat_std
    
    def calc_content_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        return F.mse_loss(input, target)

    def calc_style_loss(self, input, target):
        assert (input.size() == target.size())
        assert (target.requires_grad is False)
        input_mean, input_std = self.calc_mean_std(input)
        target_mean, target_std = self.calc_mean_std(target)
        return F.mse_loss(input_mean, target_mean) + \
               F.mse_loss(input_std, target_std)
    
    def clip_loss(self, fake_images, real_images):
        # 插值至[224, 224]
        fake_images = F.interpolate(fake_images, size=[224, 224], mode="bicubic")
        real_images = F.interpolate(real_images, size=[224, 224], mode="bicubic")
        # 对生成图像进行编码
        fake_image_embeddings = self.clip_model.encode_image(fake_images).float()
        with torch.no_grad():
            # 对真实图像进行编码
            real_image_embeddings = self.clip_model.encode_image(real_images).float()
        # 计算生成图像和真实图像clip嵌入之间的余弦相似度
        sim_scores = F.cosine_similarity(fake_image_embeddings, real_image_embeddings, dim=-1)
        # 将相似度转换为损失函数
        clip_loss = 1 - sim_scores.mean()

        return clip_loss
    
    # def warp_reg_loss(self, warp_flow):
    #     # 通过最小化相邻像素间的余弦相似度来平滑光流场，从而减少光流预测的噪声和异常值
    #     # 光流预测算法中常用的一种正则化技术
    #     dx_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, :-1, 1:]) # warp_flow在x方向（水平方向）上相邻像素的余弦相似度
    #     dy_reg = 1 - F.cosine_similarity(warp_flow[:, :, :-1, :-1], warp_flow[:, :, 1:, :-1]) # warp_flow在y方向（垂直方向）上相邻像素的余弦相似度
    #     return (dx_reg + dy_reg).sum()

    # def _tensor_size(self,t):
    #     return t.size()[1]*t.size()[2]*t.size()[3]
    
    # def tv_loss(self,x):
    #     batch_size = x.size()[0]
    #     h_x = x.size()[2]
    #     w_x = x.size()[3]
    #     count_h = self._tensor_size(x[:,:,1:,:])
    #     count_w = self._tensor_size(x[:,:,:,1:])
    #     h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
    #     w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()

    #     return 2*(h_tv/count_h+w_tv/count_w)/batch_size

    def forward(self, 
                codebook1_loss, 
                quant_ref, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                transfer_y,
                x1, x2, y,
                # flow,
                loss_ita_p, loss_ita_s, dist_loss,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        ### TODO ++ style loss [1.no / 2.feat quant_y & quant_s / 3.img gray]
        # 1. no style loss
        # 2. feat quant_y & quant_s
        # style_loss = self.calc_style_loss(reconstructions, quant_ref)
        # 3. img gray
        # style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))

        
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)

        # warp reg loss : regularize the TPS warping field to be smooth
        # warp_loss = self.warp_reg_loss(flow)

        # align_loss = loss_ita_p + loss_ita_s + 0.01 * dist_loss
        align_loss = loss_ita_p + loss_ita_s + dist_loss

        # tv_loss = self.tv_loss(y)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(reconstructions.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + self.reverse_weight * reverse_loss  + \
            + self.clip_weight * clip_loss + \
            + self.align_weight * align_loss 
            # + self.TVLoss_weight * tv_loss
            # + self.warp_weight * warp_loss+ \
            # + self.style_weight * style_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()

            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                   "{}/clip_loss".format(split): clip_loss.detach().mean(),
                #    "{}/style_loss".format(split): style_loss.detach().mean(),
                #    "{}/warp_loss".format(split): warp_loss.detach().mean(),
                #    "{}/tv_loss".format(split): tv_loss,
                   "{}/align_loss".format(split): align_loss,
                   "{}/loss_ita_p".format(split): loss_ita_p,
                   "{}/loss_ita_s".format(split): loss_ita_s,
                   "{}/dist_loss".format(split): dist_loss,
                   "{}/d_weight".format(split): d_weight.detach(),
                   "{}/disc_factor".format(split): torch.tensor(disc_factor),
                   "{}/g_loss".format(split): g_loss.detach().mean(),
                   }
            # if identity_loss is not None:
            #     log["{}/identity_loss".format(split)] = identity_loss.detach().mean()
            if diff_identity is not None:
                log["{}/diff_identity".format(split)] = diff_identity.detach().mean()
            return loss, aeloss, log

        if optimizer_idx == 1:
            # second pass for discriminator update
            if cond is None: # none # 运行这一部分
                logits_real = self.discriminator(quant_ref.contiguous().detach())
                logits_fake = self.discriminator(reconstructions.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((quant_ref.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((reconstructions.contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            ### disc_loss
            d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

