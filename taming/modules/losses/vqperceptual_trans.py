import torch
import torch.nn as nn
import torch.nn.functional as F

from taming.modules.losses.lpips import LPIPS
from taming.modules.discriminator.model import NLayerDiscriminator, weights_init, EsDiscriminator

import clip
from kornia.color import rgb_to_grayscale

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



# Defines the GAN loss which uses either LSGAN or the regular GAN.
# When LSGAN is used, it is basically same as MSELoss,
# but it abstracts away the need to create the target label tensor
# that has the same size as the input
class GANLoss(nn.Module):
    def __init__(self, use_lsgan=True, target_real_label=1.0, target_fake_label=0.0, reduceme=False):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.reduceme = reduceme
        if use_lsgan:
            self.loss = nn.MSELoss(reduce=False)
        else:
            self.loss = nn.BCELoss(reduce=False)

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(input)

    def __call__(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        loss = self.loss(input, target_tensor).view(input.size(0), -1).mean(1)
        if self.reduceme:
            return torch.mean(loss)
        return loss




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



class VQLPIPS_img(nn.Module):
    """ img级别鉴别器损失 """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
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
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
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
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(y.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((y.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean()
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
                logits_real = self.discriminator(x2.contiguous().detach())
                logits_fake = self.discriminator(y.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((x2.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((y.contiguous().detach(), cond), dim=1))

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


class VQLPIPS_img_grayDis(nn.Module):
    """ img级别鉴别器损失(灰度图) """
    def __init__(self, disc_start, codebook1_weight=1.0, codebook2_weight=1.0, G_step=1, 
                 disc_num_layers=3, disc_in_channels=3, disc_factor=1.0, disc_weight=1.0,
                 reverse_weight=1.0,
                 style_weight=10.0,
                 use_actnorm=False, disc_conditional=False,
                 disc_ndf=64, disc_loss="hinge"):
        super().__init__()
        assert disc_loss in ["hinge", "vanilla"]
        self.codebook1_weight = codebook1_weight
        # self.codebook2_weight = codebook2_weight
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
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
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
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean()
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
                logits_real = self.discriminator(rgb_to_grayscale(x2).repeat(1, 3, 1, 1).contiguous().detach())
                logits_fake = self.discriminator(rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).repeat(1, 3, 1, 1).contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).repeat(1, 3, 1, 1).contiguous().detach(), cond), dim=1))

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


class VQLPIPS_img_clip(nn.Module):
    """ img级别鉴别器损失 """
    """ + clip """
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
        # self.style_weight = style_weight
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
        clip.model.convert_weights(self.clip_model)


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
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        if mapped_reconstructions is None: # none
            reverse_loss = self.calc_content_loss(reconstructions, quant)
        else:
            reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
        
        clip_loss = self.clip_loss(y, x1)

        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        
        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(y.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((y.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            # aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean()
            aeloss = self.reverse_weight * reverse_loss + self.codebook1_weight * codebook1_loss.mean() + self.clip_weight * clip_loss
            # + self.style_weight * style_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                #    "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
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
                logits_real = self.discriminator(x2.contiguous().detach())
                logits_fake = self.discriminator(y.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((x2.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((y.contiguous().detach(), cond), dim=1))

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



class VQLPIPS_img_grayDis_clip(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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
        # self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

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
            
        # clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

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
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
             + self.reverse_weight * reverse_loss + self.style_weight * style_loss
            # + self.clip_weight * clip_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/clip_loss".format(split): clip_loss.detach().mean(),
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



class VQLPIPS_img_grayDis_clip_nostyle(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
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
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
             + self.reverse_weight * reverse_loss + self.clip_weight * clip_loss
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


class VQLPIPS_img_grayDis_noreverse(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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
                quant_ref, # inputs, # quant_ref
                reconstructions, # quant_y
                quant, # quant_x
                x1, x2, y,
                # indices_ref, indices, 
                optimizer_idx, global_step, last_layer=None, cond=None, split="train", 
                mapped_reconstructions=None, 
                diff_identity=None, quant_identity=None):

        # style_loss = self.calc_style_loss(reconstructions, inputs)
        style_loss = self.calc_style_loss(rgb_to_grayscale(y), rgb_to_grayscale(x2))
        # if mapped_reconstructions is None: # none
        #     reverse_loss = self.calc_content_loss(reconstructions, quant)
        # else:
        #     reverse_loss = self.calc_content_loss(mapped_reconstructions, quant)
            
        # if quant_identity is not None:
        #     identity_loss = self.calc_content_loss(quant_identity, inputs)
        # else: # none
        #     identity_loss = None
            
        clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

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
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
            + self.style_weight * style_loss + self.clip_weight * clip_loss
            #  + self.reverse_weight * reverse_loss 
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                #    "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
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


################################# 暂时无效果 #################################
class VQLPIPS_EsDis(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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

        self.discriminator = EsDiscriminator(embed_dim=256)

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

        # ### clip loss
        # # device = "cuda" if torch.cuda.is_available() else "cpu"
        # # self.clip_model, _ = clip.load("ViT-B/32")
        # self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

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
            
        # clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update
            if cond is None: # none # 运行这一部分
                assert not self.disc_conditional
                logits_fake = self.discriminator(y.contiguous())
            else:
                assert self.disc_conditional
                logits_fake = self.discriminator(torch.cat((y.contiguous(), cond), dim=1))
            g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean() + \
            + self.reverse_weight * reverse_loss

            # + self.style_weight * style_loss 
            # + self.clip_weight * clip_loss

            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/clip_loss".format(split): clip_loss.detach().mean(),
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
                logits_real = self.discriminator(x2.contiguous().detach())
                logits_fake = self.discriminator(y.contiguous().detach())
            else:
                logits_real = self.discriminator(torch.cat((x2.contiguous().detach(), cond), dim=1))
                logits_fake = self.discriminator(torch.cat((y.contiguous().detach(), cond), dim=1))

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

################################# 暂时无效果 #################################
class VQLPIPS_gray_lsgan_style_clip_reverse(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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

        
        self.criterionGAN = GANLoss(use_lsgan=True, target_real_label=1.0, target_fake_label=0.0, reduceme=True)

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

        # now the GAN part
        if optimizer_idx == 0:
            # generator update

            ########## loss A Reconstruction ##########

            # GAN loss D_B(G_B(B))
            g_loss = 0
            logits_fake = self.discriminator(rgb_to_grayscale(y))
            g_loss = self.criterionGAN(logits_fake, True)

            # if cond is None: # none # 运行这一部分
            #     assert not self.disc_conditional
            #     logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            # else:
            #     assert self.disc_conditional
            #     logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            # g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
             + self.reverse_weight * reverse_loss + self.style_weight * style_loss + self.clip_weight * clip_loss
            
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

            ##########  Discriminator B ##########
            # Fake loss
            logits_fake = self.discriminator(rgb_to_grayscale(y.detach()))
            loss_D_B_fake = self.criterionGAN(logits_fake, False)

            # Real loss
            logits_real = self.discriminator(rgb_to_grayscale(x2))
            loss_D_B_real = self.criterionGAN(logits_real, True)


            # if cond is None: # none # 运行这一部分
            #     logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
            #     logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            # else:
            #     logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
            #     logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            # ### disc_loss
            # d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            # disc_loss
            d_loss = torch.mean(disc_factor * (loss_D_B_real + loss_D_B_fake)) * 0.5

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log

class VQLPIPS_gray_lsgan_reverse(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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

        
        self.criterionGAN = GANLoss(use_lsgan=True, target_real_label=1.0, target_fake_label=0.0, reduceme=True)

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
        # self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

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
            
        # clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

        # now the GAN part
        if optimizer_idx == 0:
            # generator update

            ########## loss A Reconstruction ##########

            # GAN loss D_B(G_B(B))
            g_loss = 0
            logits_fake = self.discriminator(rgb_to_grayscale(y))
            g_loss = self.criterionGAN(logits_fake, True)

            # if cond is None: # none # 运行这一部分
            #     assert not self.disc_conditional
            #     logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous())
            # else:
            #     assert self.disc_conditional
            #     logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous(), cond), dim=1))
            # g_loss = -torch.mean(logits_fake)
            
            d_weight = torch.tensor(self.discriminator_weight) 
            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            ### aeloss
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
             + self.reverse_weight * reverse_loss 
            # + self.clip_weight * clip_loss
            #  + self.style_weight * style_loss 
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/clip_loss".format(split): clip_loss.detach().mean(),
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

            ##########  Discriminator B ##########
            # Fake loss
            logits_fake = self.discriminator(rgb_to_grayscale(y.detach()))
            loss_D_B_fake = self.criterionGAN(logits_fake, False)

            # Real loss
            logits_real = self.discriminator(rgb_to_grayscale(x2))
            loss_D_B_real = self.criterionGAN(logits_real, True)


            # if cond is None: # none # 运行这一部分
            #     logits_real = self.discriminator(rgb_to_grayscale(x2).contiguous().detach())
            #     logits_fake = self.discriminator(rgb_to_grayscale(y).contiguous().detach())
            # else:
            #     logits_real = self.discriminator(torch.cat((rgb_to_grayscale(x2).contiguous().detach(), cond), dim=1))
            #     logits_fake = self.discriminator(torch.cat((rgb_to_grayscale(y).contiguous().detach(), cond), dim=1))

            disc_factor = adopt_weight(self.disc_factor, global_step, threshold=self.discriminator_iter_start)
            if not global_step % self.G_step == 0:
                disc_factor = disc_factor * 0.0
            # ### disc_loss
            # d_loss = disc_factor * self.disc_loss(logits_real, logits_fake)

            # disc_loss
            d_loss = torch.mean(disc_factor * (loss_D_B_real + loss_D_B_fake)) * 0.5

            log = {"{}/disc_loss".format(split): d_loss.clone().detach().mean(),
                   "{}/logits_real".format(split): logits_real.detach().mean(),
                   "{}/logits_fake".format(split): logits_fake.detach().mean()
                   }
            return d_loss, log


class VQLPIPS_img_grayDis_clip(nn.Module):
    """ img级别鉴别器损失(灰度图) """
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
        # self.clip_model, _ = clip.load("ViT-B/32", device="cpu")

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
            
        # clip_loss = self.clip_loss(y, x1)
        # clip_loss = self.clip_loss(reconstructions, quant)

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
            aeloss = self.codebook1_weight * codebook1_loss.mean()  + \
             + self.reverse_weight * reverse_loss + self.style_weight * style_loss
            # + self.clip_weight * clip_loss
            
            # if identity_loss is not None:
            #     aeloss = aeloss + self.reverse_weight * identity_loss
            if diff_identity is not None:
                aeloss = aeloss + self.codebook1_weight * diff_identity.mean()
            ### loss = aeloss + gloss
            loss = aeloss + d_weight * disc_factor * g_loss 

            log = {"{}/total_loss".format(split): loss.clone().detach().mean(),
                   "{}/quant_x2y_loss".format(split): codebook1_loss.detach().mean(),
                   "{}/reverse_loss".format(split): reverse_loss.detach().mean(),
                #    "{}/clip_loss".format(split): clip_loss.detach().mean(),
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

