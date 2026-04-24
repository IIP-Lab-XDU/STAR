""" stage 1 """
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
import torch.nn as nn
from taming.utils.config_utils import instantiate_from_config
import math
import os
from taming.modules.diffusionmodules.model import Encoder, Decoder, Encoder_downsample8, Decoder_downsample8, Encoder_Coarse_Fine, Encoder_Multi_Scale, Decoder_Multi_Scale, Decoder_cross_attention, Encoder_16_64, Decoder_16_64, Encoder_16_128, Decoder_16_128, Encoder_16_256, Decoder_16_256
## TODO
# from taming.modules.vqvae.vqbridge import VectorQuantizer2Pe as VectorQuantizer  # 这是VQBridge实现的VQ 2025/9/17
from taming.modules.vqvae.quantize import VectorQuantizer2 
from taming.modules.vqvae.quantize import VectorQuantizer2Pe as VectorQuantizer  # 这是原来的VQ
from taming.modules.vqvae.quantize import VectorQuantizerDownSample8, VectorQuantizer2PeDispersiveLoss, VectorQuantizer2PeDispersiveLossTwo
from taming.modules.vqvae.quantize import VectorQuantizerCascade
import time

def load_model(model, pretrained_dict, key):
    model_dict = model.state_dict()
    new_dict = {}
    for k, v in pretrained_dict.items():
        if k.startswith(key):
            new_dict[k[len(key)+1:]] = v
    model.load_state_dict(new_dict)


class CL_VQRefiner(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,  # tell vector quantizer to return indices as bhw
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 use_lora=False,
                 lora_rank=4,
                 lora_alpha=1,
                 style_id=0,  # 用于标识不同风格
                 ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        if self.use_quantize:
            self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')
            
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor
        # LoRA配置
        self.use_lora = use_lora
        self.style_id = style_id


    # def init_from_ckpt(self, path, ignore_keys=None):
    #     if ignore_keys is None:
    #         ignore_keys = []
    #     sd = torch.load(path, map_location="cpu")["state_dict"]
    #     keys = list(sd.keys())

    #     for k in keys:
    #         for ik in ignore_keys:
    #             if k.startswith(ik):
    #                 print(f"Deleting key {k} from state_dict.")
    #                 del sd[k]
    #     self.load_state_dict(sd, strict=False)
    #     print(f"Restored from {path}")

    def init_from_ckpt(self, path, ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu")["state_dict"]

        # ==== 先做 ignore_keys ====
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]

        # ==== 专门处理 quantart.embedding.weight ====
        key = "quantize.embedding.weight"
        if key in sd:
            ckpt_w = sd[key]
            model_w = self.state_dict()[key]
            if ckpt_w.shape != model_w.shape:
                print(f"[{key}] shape mismatch: ckpt {ckpt_w.shape} -> model {model_w.shape}")
                # 只保留前 512 个 codebook 向量
                sd[key] = ckpt_w[:model_w.shape[0]]
                print(f"Truncated {key} to {sd[key].shape}")

        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")


    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        # import sys
        # # 打开文件，用于写入
        # with open('output_vqgan.txt', 'w') as f:
        #     # 将标准输出（stdout）重定向到文件对象
        #     sys.stdout = f
        #     # 所有 print 的输出将写入到文件中
        #     print(self)
        #     print("--------------------------------------------------------------------------------------------------------------")
        #     for name, param in self.named_parameters():
        #         print(f"参数层：{name}, requires_grad={param.requires_grad}")
        # # 重定向回标准输出
        # sys.stdout = sys.__stdout__
        # exit()
        # self.decoder.conv_out.weight.requires_grad = True

        # 加depth：
        # style_img, depth_img = self.get_input(batch, self.image_key)
        # # print(x.shape)
        # # exit()
        # x = []
        # x.append(style_img)
        # x.append(depth_img)
        # xrec, qloss = self(x)

        # if optimizer_idx == 0:
        #     # autoencode
        #     aeloss, log_dict_ae = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")

        #     self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return aeloss

        # if optimizer_idx == 1:
        #     # discriminator
        #     discloss, log_dict_disc = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")
        #     self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return discloss

        # 不加depth，jyf原始代码：
        x= self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        # print(f'!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!{optimizer_idx}')
        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    
    # 当经过多个batch, 默认49个step的训练后，会进行验证，运行validation_step函数
    def validation_step(self, batch, batch_idx):
        # 不加depth，jyf原始模型：
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        # rec_loss = log_dict_ae["val/rec_loss"]
        self.log("val/aeloss", aeloss,
                prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict
        
        # # Combine log dictionaries
        # combined_log_dict = {**log_dict_ae, **log_dict_disc}
        # # Log all metrics with a single call
        # self.log_dict(combined_log_dict)
        
        # return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        # 将参数分为LoRA参数和非LoRA参数
        lora_params = []
        other_params = []

        # 收集编码器参数
        for name, param in self.encoder.named_parameters():
            if 'lora' in name:
                lora_params.append(param)
            else:
                other_params.append(param)

        # 添加量化器参数
        other_params.extend(list(self.quant_conv.parameters()))

        if not self.freeze_decoder:
            # 收集解码器参数
            for name, param in self.decoder.named_parameters():
                if 'lora' in name:
                    lora_params.append(param)
                else:
                    other_params.append(param)
            other_params.extend(list(self.post_quant_conv.parameters()))

        if self.use_quantize:
            other_params.extend(list(self.quantize.parameters()))

        # if self.use_cross_attention:
        #     other_params.extend(list(self.cross_attention.parameters()))

        # if self.use_channel and self.use_spatial:
        #     other_params.extend(list(self.CSAttn.parameters()))
        
        # 为LoRA参数使用更高的学习率
        param_groups = [
            {'params': other_params, 'lr': lr},
            {'params': lora_params, 'lr': lr * 10}  # LoRA参数使用10倍学习率
        ]

        opt_ae = torch.optim.Adam(param_groups, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def set_style(self, style_id):
        """切换当前使用的风格"""
        from taming.modules.lora import set_model_lora_active
        self.style_id = style_id
        # 激活对应风格的LoRA层
        set_model_lora_active(self.encoder, True, style_id)
        if not self.freeze_decoder:
            set_model_lora_active(self.decoder, True, style_id)

    def save_style_lora(self, save_path):
        """保存当前风格的LoRA参数，包含完整的层级前缀"""
        state_dict = {}
        
        # 保存编码器的LoRA参数，添加'encoder.'前缀
        for name, module in self.encoder.named_modules():
            if hasattr(module, 'lora'):
                state_dict[f'encoder.{name}.lora.down.weight'] = module.lora.down.weight
                state_dict[f'encoder.{name}.lora.up.weight'] = module.lora.up.weight
            if hasattr(module, 'conv_out'):
                state_dict[f'encoder.conv_out.weight'] = module.conv_out.weight
        
        # 保存解码器的LoRA参数，添加'decoder.'前缀
        if not self.freeze_decoder:
            for name, module in self.decoder.named_modules():
                if hasattr(module, 'lora'):
                    state_dict[f'decoder.{name}.lora.down.weight'] = module.lora.down.weight
                    state_dict[f'decoder.{name}.lora.up.weight'] = module.lora.up.weight
                if hasattr(module, 'conv_out'):
                    state_dict[f'decoder.conv_out.weight'] = module.conv_out.weight
        # 保存判别器参数：
        disc_state_dict = self.loss.discriminator.state_dict()
        for k, v in disc_state_dict.items():
            state_dict[f'loss.discriminator.{k}'] = v

        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(state_dict, save_path)
        print(f"LoRA参数已保存到: {save_path}")
        print(f"保存的参数数量: {len(state_dict)}")

    def load_style_lora(self, load_path, style_id=None):
        """加载指定风格的LoRA参数"""
        if style_id is not None:
            self.style_id = style_id
        state_dict = torch.load(load_path)
        # 加载LoRA参数
        for name, module in self.named_modules():
            if hasattr(module, 'lora'):
                if f'style_{self.style_id}_' in module.lora_prefix:
                    if f'{name}.lora.down.weight' in state_dict:
                        module.lora.down.weight.data.copy_(state_dict[f'{name}.lora.down.weight'])
                    if f'{name}.lora.up.weight' in state_dict:
                        module.lora.up.weight.data.copy_(state_dict[f'{name}.lora.up.weight'])

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()

        # 记录开始时间
        # start_time = time.perf_counter()
        # x = self.get_input(batch, self.image_key)
        # x=x.to(self.device)
        # xrec, _ = self(x)
        # # 记录结束时间
        # end_time = time.perf_counter()
        # # 计算推理时间
        # inference_time = end_time - start_time
        # # 打印推理时间
        # # print("***************************************************************")
        # print(f"Inference time: {inference_time:.4f} seconds")  # 训练的时候执行了这个
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time
        print(f"Inference time: {inference_time:.4f} seconds")
        with open('/data/jyf/VQRefiner/QuantArt/txt/infer_time_CLoSeR.txt', 'a') as f:
                f.write(f"{inference_time:.4f}\n")
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        # xrec = replace_high_frequency(input=x, recon=xrec)  # 替换重建图像的高频信息为输入图像的高频信息
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log

            
            # with open('/data/jyf/VQRefiner/QuantArt/Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x


### original VQModel:
class VQModel(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,  # tell vector quantizer to return indices as bhw
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        if self.use_quantize:
            self.quantize = VectorQuantizer2(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')
            
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, k):
        x = batch[k]
        if len(x.shape) == 3:
            x = x[..., None]
        x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
        return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        self.decoder.conv_out.weight.requires_grad = True
            
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    def validation_step(self, batch, batch_idx):
        self.decoder.conv_out.weight.requires_grad = True
        
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        rec_loss = log_dict_ae["val/rec_loss"]
        # self.log("val/rec_loss", rec_loss,
        #            prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/aeloss", aeloss,
                   prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        parameter_list = list(self.encoder.parameters())+ \
                        list(self.quant_conv.parameters())

        if not self.freeze_decoder:
            parameter_list = parameter_list + \
                        list(self.decoder.parameters())+ \
                        list(self.post_quant_conv.parameters())
        if self.use_quantize:
            parameter_list = parameter_list + \
                        list(self.quantize.parameters())
        opt_ae = torch.optim.Adam(parameter_list,
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time
        print(f"Inference time: {inference_time:.4f} seconds")
        # with open('/data/jyf/VQRefiner/QuantArt/txt/infer_time_vqgan.txt', 'a') as f:
        #         f.write(f"{inference_time:.4f}\n")
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x



# stage-1
class VQModel_jyf(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,  # tell vector quantizer to return indices as bhw
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        if self.use_quantize:
            self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')
            
        self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

        self.fine_tune_loss = 0


    def init_from_ckpt(self, path, ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())

        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        if isinstance(input, list):  # 测试时微调：
            if len(input) == 3:
                # print(self.encoder)
                # print(self.quant_conv)
                # exit()
                # input[0] : stylized latents
                # input[1] : style latents
                # input[2] : content latents
                # print(input[0].shape) # [1,3,256,256]

                h_stylized = self.encoder(input[0])
                h_stylized = self.quant_conv(h_stylized)
                h_style = self.encoder(input[1])
                h_style = self.quant_conv(h_style)
                # h_content = self.encoder(input[2])
                # h_content = self.quant_conv(h_content)
                
                z = []
                z.append(h_stylized) 
                z.append(h_style)
                z.append(input[2])
                quant_stylized, emb_loss_stylized, info_stylized = self.quantize(z)
                
                dec = self.decode(quant_stylized)
                return dec, emb_loss_stylized
            elif len(input) == 2:
                # training phase:
                # input[0]:style image
                # input[1]:depth map of style image 
                stylized_latents = self.encoder(input[0])
                stylized_latents = self.quant_conv(stylized_latents)
                temp = []
                temp.append(stylized_latents)
                temp.append(input[1])
                quant_stylized, emb_loss_stylized, info_stylized = self.quantize(temp)
                
                dec = self.decode(quant_stylized)
                return dec, emb_loss_stylized
        else:
            quant, diff, _ = self.encode(input)
            dec = self.decode(quant)
            return dec, diff

    def get_input(self, batch, k):
        x = batch[k]
        if isinstance(x, list):
            if len(x[0].shape) == 3:
                x[0] = x[0][..., None]
            b,c,h,w = x[0].shape
            if h != w:
                x[0] = x[0].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()  # [1,3,256,256]
            if len(x[1].shape) == 3:
                x[1] = x[1][..., None]
            b,c,h,w = x[1].shape
            if h!= w:
                x[1] = x[1].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()  # [1,1,256,256]
            if len(x) == 3:
                if len(x[2].shape) == 3:
                    x[2] = x[2][..., None]
                x[2] = x[2].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
            # res = torch.cat((x[0],x[1]),dim=1)
            return x[0], x[1]
        else:
            if len(x.shape) == 3:
                x = x[..., None]
            x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
            return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        # import sys
        # # 打开文件，用于写入
        # with open('output_vqgan.txt', 'w') as f:
        #     # 将标准输出（stdout）重定向到文件对象
        #     sys.stdout = f
        #     # 所有 print 的输出将写入到文件中
        #     print(self)
        #     print("--------------------------------------------------------------------------------------------------------------")
        #     for name, param in self.named_parameters():
        #         print(f"参数层：{name}, requires_grad={param.requires_grad}")
        # # 重定向回标准输出
        # sys.stdout = sys.__stdout__
        # exit()
        # self.decoder.conv_out.weight.requires_grad = True

        # 加depth：
        # style_img, depth_img = self.get_input(batch, self.image_key)
        # # print(x.shape)
        # # exit()
        # x = []
        # x.append(style_img)
        # x.append(depth_img)
        # xrec, qloss = self(x)

        # if optimizer_idx == 0:
        #     # autoencode
        #     aeloss, log_dict_ae = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")

        #     self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return aeloss

        # if optimizer_idx == 1:
        #     # discriminator
        #     discloss, log_dict_disc = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")
        #     self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return discloss

        # 不加depth，jyf原始代码：
        x= self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss

    
    # 当经过多个batch, 默认49个step的训练后，会进行验证，运行validation_step函数
    def validation_step(self, batch, batch_idx):
        # 不加depth，jyf原始模型：
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        # rec_loss = log_dict_ae["val/rec_loss"]
        self.log("val/aeloss", aeloss,
                prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict
        
        # # Combine log dictionaries
        # combined_log_dict = {**log_dict_ae, **log_dict_disc}
        # # Log all metrics with a single call
        # self.log_dict(combined_log_dict)
        
        # return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        parameter_list = list(self.encoder.parameters())+ \
                        list(self.quant_conv.parameters())

        if not self.freeze_decoder:
            parameter_list = parameter_list + \
                        list(self.decoder.parameters())+ \
                        list(self.post_quant_conv.parameters())
        if self.use_quantize:
            parameter_list = parameter_list + \
                        list(self.quantize.parameters())
        opt_ae = torch.optim.Adam(parameter_list,
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()

        # 记录开始时间
        # start_time = time.perf_counter()
        # x = self.get_input(batch, self.image_key)
        # x=x.to(self.device)
        # xrec, _ = self(x)
        # # 记录结束时间
        # end_time = time.perf_counter()
        # # 计算推理时间
        # inference_time = end_time - start_time
        # # 打印推理时间
        # # print("***************************************************************")
        # print(f"Inference time: {inference_time:.4f} seconds")  # 训练的时候执行了这个
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        x = x.to(self.device)
        xrec, _ = self(x)
        end_time = time.perf_counter()
        inference_time = end_time - start_time
        print(f"Inference time: {inference_time:.4f} seconds")
        with open('/data/jyf/VQRefiner/QuantArt/txt/infer_time_vqgan_pe.txt', 'a') as f:
                f.write(f"{inference_time:.4f}\n")
        if x.shape[1] > 3:
            # colorize with random projection
            assert xrec.shape[1] > 3
            x = self.to_rgb(x)
            xrec = self.to_rgb(xrec)
        # xrec = replace_high_frequency(input=x, recon=xrec)  # 替换重建图像的高频信息为输入图像的高频信息
        log["inputs"] = x
        log["reconstructions"] = xrec
        return log
            # # 将推理时间写入文件
            # with open('/data/jyf/VQRefiner/QuantArt/ori_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x


# stage-1
class VQModel_Downsample8(pl.LightningModule):
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,  # tell vector quantizer to return indices as bhw
                 use_quantize=True,
                 freeze_decoder=False,
                 ckpt_quantize=None,
                 ):
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder_downsample8(**ddconfig)
        self.decoder = Decoder_downsample8(**ddconfig)
        self.loss = instantiate_from_config(lossconfig)
        self.use_quantize = use_quantize
        self.freeze_decoder = freeze_decoder
        if self.use_quantize:
            self.quantize = VectorQuantizerDownSample8(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        if self.freeze_decoder:
            checkpoint_quantize = torch.load(ckpt_quantize)['state_dict']
            load_model(self.quantize, checkpoint_quantize, 'quantize')
        
        if ddconfig["double_z"]:
            self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"]*2, ddconfig["z_channels"]*2, 1)
            self.post_quant_conv = torch.nn.Conv2d(ddconfig["z_channels"]*2, ddconfig["z_channels"], 1)
        else:
            self.quant_conv = torch.nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
            self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

        self.fine_tune_loss = 0
    # 修改后的加载模型函数：
    def init_from_ckpt(self, path, ignore_keys=None):
        if ignore_keys is None:
            ignore_keys = []
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())

        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        h = self.encoder(x)
        h = self.quant_conv(h)
        if self.use_quantize:
            quant, emb_loss, info = self.quantize(h)
            return quant, emb_loss, info
        else:
            return h, None, None

    def decode(self, quant):
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        
        return dec

    def decode_code(self, code_b):
        quant_b = self.quantize.embed_code(code_b)
        dec = self.decode(quant_b)
        return dec

    def forward(self, input):
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

    def get_input(self, batch, k):
        x = batch[k]
        if isinstance(x, list):
            if len(x[0].shape) == 3:
                x[0] = x[0][..., None]
            b,c,h,w = x[0].shape
            if h != w:
                x[0] = x[0].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()  # [1,3,256,256]
            if len(x[1].shape) == 3:
                x[1] = x[1][..., None]
            b,c,h,w = x[1].shape
            if h!= w:
                x[1] = x[1].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()  # [1,1,256,256]
            if len(x) == 3:
                if len(x[2].shape) == 3:
                    x[2] = x[2][..., None]
                x[2] = x[2].permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format).float()
            # res = torch.cat((x[0],x[1]),dim=1)
            return x[0], x[1]
        else:
            if len(x.shape) == 3:
                x = x[..., None]
            x = x.permute(0, 3, 1, 2).to(memory_format=torch.contiguous_format)
            return x.float()

    def training_step(self, batch, batch_idx, optimizer_idx):
        # import sys
        # # 打开文件，用于写入
        # with open('output_vqgan.txt', 'w') as f:
        #     # 将标准输出（stdout）重定向到文件对象
        #     sys.stdout = f
        #     # 所有 print 的输出将写入到文件中
        #     print(self)
        #     print("--------------------------------------------------------------------------------------------------------------")
        #     for name, param in self.named_parameters():
        #         print(f"参数层：{name}, requires_grad={param.requires_grad}")
        # # 重定向回标准输出
        # sys.stdout = sys.__stdout__
        # exit()
        # self.decoder.conv_out.weight.requires_grad = True

        # 加depth：
        # style_img, depth_img = self.get_input(batch, self.image_key)
        # # print(x.shape)
        # # exit()
        # x = []
        # x.append(style_img)
        # x.append(depth_img)
        # xrec, qloss = self(x)

        # if optimizer_idx == 0:
        #     # autoencode
        #     aeloss, log_dict_ae = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")

        #     self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return aeloss

        # if optimizer_idx == 1:
        #     # discriminator
        #     discloss, log_dict_disc = self.loss(qloss, style_img, xrec, optimizer_idx, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="train")
        #     self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        #     self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        #     return discloss

        # 不加depth，jyf原始代码：
        x= self.get_input(batch, self.image_key)
        xrec, qloss = self(x)

        if optimizer_idx == 0:
            # autoencode
            aeloss, log_dict_ae = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")

            self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return aeloss

        if optimizer_idx == 1:
            # discriminator
            discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                            last_layer=self.get_last_layer(), split="train")
            self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
            self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
            return discloss
    
    def testing_fine_tune(self, x):
        for params in self.parameters():
            params.requires_grad = False
        if hasattr(self.quantize, "embedding"):
            for params in self.quantize.parameters():
                params.requires_grad = True
        xrec, qloss = self(x)
        optimizer_idx = 0
        discloss, log_dict_disc = self.loss(qloss, x, xrec, optimizer_idx, self.global_step,
                                        last_layer=self.get_last_layer(), split="train")
        
        self.log("testing_fine_tune/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)
        return discloss

    # def validation_step(self, batch, batch_idx):
    #     self.decoder.conv_out.weight.requires_grad = True
        
    #     x = self.get_input(batch, self.image_key)
    #     xrec, qloss = self(x)
    #     aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
    #                                         last_layer=self.get_last_layer(), split="val")

    #     discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
    #                                         last_layer=self.get_last_layer(), split="val")
    #     rec_loss = log_dict_ae["val/rec_loss"]
    #     self.log("val/rec_loss", rec_loss,
    #                prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
    #     self.log("val/aeloss", aeloss,
    #                prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
    #     self.log_dict(log_dict_ae)
    #     self.log_dict(log_dict_disc)
    #     return self.log_dict

    
    # 当经过多个batch, 默认49个step的训练后，会进行验证，运行validation_step函数
    def validation_step(self, batch, batch_idx):
        # 加depth：
        # style_img, depth_img = self.get_input(batch, self.image_key)
        # x = []
        # x.append(style_img)
        # x.append(depth_img)

        # xrec, qloss = self(x)
        # aeloss, log_dict_ae = self.loss(qloss, style_img, xrec, 0, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="val")

        # discloss, log_dict_disc = self.loss(qloss, style_img, xrec, 1, self.global_step,
        #                                     last_layer=self.get_last_layer(), split="val")
        # # rec_loss = log_dict_ae["val/rec_loss"]
        # self.log("val/aeloss", aeloss,
        #         prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # self.log_dict(log_dict_ae)
        # self.log_dict(log_dict_disc)
        # return self.log_dict
        
        # 不加depth，jyf原始模型：
        x = self.get_input(batch, self.image_key)
        xrec, qloss = self(x)
        aeloss, log_dict_ae = self.loss(qloss, x, xrec, 0, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")

        discloss, log_dict_disc = self.loss(qloss, x, xrec, 1, self.global_step,
                                            last_layer=self.get_last_layer(), split="val")
        # rec_loss = log_dict_ae["val/rec_loss"]
        self.log("val/aeloss", aeloss,
                prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log_dict(log_dict_ae)
        self.log_dict(log_dict_disc)
        return self.log_dict
        
        # # Combine log dictionaries
        # combined_log_dict = {**log_dict_ae, **log_dict_disc}
        # # Log all metrics with a single call
        # self.log_dict(combined_log_dict)
        
        # return self.log_dict

    def configure_optimizers(self):
        lr = self.learning_rate
        parameter_list = list(self.encoder.parameters())+ \
                        list(self.quant_conv.parameters())

        if not self.freeze_decoder:
            parameter_list = parameter_list + \
                        list(self.decoder.parameters())+ \
                        list(self.post_quant_conv.parameters())
        if self.use_quantize:
            parameter_list = parameter_list + \
                        list(self.quantize.parameters())
        opt_ae = torch.optim.Adam(parameter_list,
                                  lr=lr, betas=(0.5, 0.9))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(),
                                    lr=lr, betas=(0.5, 0.9))
        return [opt_ae, opt_disc], []

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def log_images(self, batch, **kwargs):
        log = dict()

        # 记录开始时间
        start_time = time.perf_counter()
        x = self.get_input(batch, self.image_key)
        if isinstance(x, list):  ## fyj,测试stylized和style一一对应时，用style微调codebook
            if len(x) == 3:
                x[0] = x[0].to(self.device)  # stylized
                x[1] = x[1].to(self.device)  # style
                x[2] = x[2].to(self.device)  # content
                # res = self.testing_fine_tune(x)
                
                xrec, _ = self(x)
                # 记录结束时间
                end_time = time.perf_counter()
                # 计算推理时间
                inference_time = end_time - start_time
                # 打印推理时间
                # print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
                print(f"Inference time: {inference_time:.4f} seconds")
                if x[0].shape[1] > 3:
                    # colorize with random projection
                    print("x[0].shape[1] > 3")
                    assert xrec.shape[1] > 3
                    x[0] = self.to_rgb(x[0])
                    xrec = self.to_rgb(xrec)
                log["inputs"] = x[0]
                log["reconstructions"] = xrec
                return log
            elif len(x) == 2:
                x[0] = x[0].to(self.device)  # style image
                x[1] = x[1].to(self.device)  # depth map of style image
                # res = self.testing_fine_tune(x)
                # print(x[0].shape)
                # print(x[1].shape)
                # exit()
                xrec, _ = self(x)
                # 记录结束时间
                end_time = time.perf_counter()
                # 计算推理时间
                inference_time = end_time - start_time
                # 打印推理时间
                print("&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&&")
                print(f"Inference time: {inference_time:.4f} seconds")
                if x[0].shape[1] > 3:
                    # colorize with random projection
                    print("x[0].shape[1] > 3")
                    assert xrec.shape[1] > 3
                    x[0] = self.to_rgb(x[0])
                    xrec = self.to_rgb(xrec)
                log["inputs"] = x[0]
                log["reconstructions"] = xrec
                return log
        else:
            if len(x)==2:
                # x[0]: style with depth
                # x[1]: style
                print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
                if isinstance(x, tuple):
                    x = list(x)
                x[0] = x[0].to(self.device)
                x[1] = x[1].to(self.device)
                xrec, _ = self(x)
                # 记录结束时间
                end_time = time.perf_counter()
                # 计算推理时间
                inference_time = end_time - start_time
                # 打印推理时间
                # print("***************************************************************")
                print(f"Inference time: {inference_time:.4f} seconds")  # 训练的时候执行了这个
                if x[0].shape[1] > 3:
                    # colorize with random projection
                    assert xrec.shape[1] > 3
                    x[0] = self.to_rgb(x[0])
                    xrec = self.to_rgb(xrec)
                log["inputs"] = x[0]
                log["reconstructions"] = xrec
                return log
            else:
                x=x.to(self.device)
                xrec, _ = self(x)
                # 记录结束时间
                end_time = time.perf_counter()
                # 计算推理时间
                inference_time = end_time - start_time
                # 打印推理时间
                # print("***************************************************************")
                print(f"Inference time: {inference_time:.4f} seconds")  # 训练的时候执行了这个
                if x.shape[1] > 3:
                    # colorize with random projection
                    assert xrec.shape[1] > 3
                    x = self.to_rgb(x)
                    xrec = self.to_rgb(xrec)
                # xrec = replace_high_frequency(input=x, recon=xrec)  # 替换重建图像的高频信息为输入图像的高频信息
                log["inputs"] = x
                log["reconstructions"] = xrec
                return log
            # # 将推理时间写入文件
            # with open('/data/jyf/VQRefiner/QuantArt/ori_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_AP_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_SHINKAI_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_ori_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")
            # with open('/data/jyf/VQRefiner/QuantArt/test_Select_Chipphi_inferT.txt', 'a') as f:
            #     f.write(f"{inference_time:.4f}\n")

    def to_rgb(self, x):
        assert self.image_key == "segmentation"
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        x = 2.*(x-x.min())/(x.max()-x.min()) - 1.
        return x

class SELayer(torch.nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(channel, channel // reduction),
            torch.nn.ReLU(inplace=True),
            torch.nn.Linear(channel // reduction, channel),
            torch.nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class PositionalEncoding2D(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.embed_dim = embed_dim
        if embed_dim % 4 != 0:
            raise ValueError("Embedding dimension must be divisible by 4.")

    def forward(self, H, W):
        """
        Returns: [1, C, H, W] 2D sine-cosine position encoding
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pe = torch.zeros(self.embed_dim, H, W, device=device)

        half_dim = self.embed_dim // 2
        div_term = torch.exp(torch.arange(0, half_dim, 2, device=device) * -(math.log(10000.0) / half_dim))

        pos_w = torch.arange(W, device=device).unsqueeze(1)
        pos_h = torch.arange(H, device=device).unsqueeze(1)

        pe[0::4, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, H, 1)
        pe[1::4, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, H, 1)
        pe[2::4, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, W)
        pe[3::4, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, W)

        return pe.unsqueeze(0)  # [1, C, H, W]
