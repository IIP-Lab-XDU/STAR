import argparse, os, sys, datetime, glob, importlib
from omegaconf import OmegaConf
import numpy as np
from PIL import Image
import torch
import torchvision
from torch.utils.data import random_split, DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning.utilities.distributed import rank_zero_only
import os
import sys
import datetime
import argparse
import glob
import importlib
import yaml
import time

from taming.data.utils import custom_collate

            
def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    temp = getattr(importlib.import_module(module, package=None), cls)
    return getattr(importlib.import_module(module, package=None), cls)


def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
        "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )

    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        '--gpu', 
        type=str, 
        default='0', 
        help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU'
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument("-p", "--project", help="name of new or path to existing project")
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        # default=23,
        default=42,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "--use_lora",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="enable LoRA for multi-style training",
    )
    parser.add_argument(
        "--expand_style",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="expand one style to multi styles",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=4,
        help="LoRA rank for low-rank adaptation",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=32.0,
        help="LoRA alpha scaling factor",
    )
    parser.add_argument(
        "--style_id",
        type=str,
        default="default",
        help="style identifier for LoRA training",
    )
    parser.add_argument(
        "--save_lora_every",
        type=int,
        default=10,
        help="save LoRA weights every N epochs",
    )
    parser.add_argument(
        "--lora_save_dir",
        type=str,
        default="lora_weights",
        help="directory to save LoRA weights",
    )
    
    # parser.add_argument(
    #     "--test_lora_ckpt",
    #     type=str,
    #     default="",
    #     help="find specific style best lora ckpt",
    # )
    
    parser.add_argument("--style_weights", type=str)
    return parser


def nondefault_trainer_args(opt):
    parser = argparse.ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    args = parser.parse_args([])
    return sorted(k for k in vars(args) if getattr(opt, k) != getattr(args, k))


def instantiate_from_config(config):
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))


class WrappedDataset(Dataset):
    """Wraps an arbitrary object with __len__ and __getitem__ into a pytorch dataset"""
    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class DataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, batch_size, train=None, validation=None, test=None, test_style = None,
                 wrap=False, num_workers=None):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size*2
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = self._val_dataloader
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = self._test_dataloader
        self.wrap = wrap

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            instantiate_from_config(data_cfg)

    def setup(self, stage=None):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)
        if self.wrap:
            for k in self.datasets:
                self.datasets[k] = WrappedDataset(self.datasets[k])

    def _train_dataloader(self):
        return DataLoader(self.datasets["train"], batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True, collate_fn=custom_collate)

    def _val_dataloader(self):
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)

    def _test_dataloader(self):
        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers, collate_fn=custom_collate)


class SetupCallback(Callback):
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config, lightning_config):
        super().__init__()
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.lightning_config = lightning_config

    def on_pretrain_routine_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # Create logdirs and save configs
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            print("Project config")
            print(self.config.pretty())
            OmegaConf.save(self.config,
                           os.path.join(self.cfgdir, "{}-project.yaml".format(self.now)))

            print("Lightning config")
            print(self.lightning_config.pretty())
            OmegaConf.save(OmegaConf.create({"lightning": self.lightning_config}),
                           os.path.join(self.cfgdir, "{}-lightning.yaml".format(self.now)))

        else:
            # ModelCheckpoint callback created log directory --- remove it
            if not self.resume and os.path.exists(self.logdir):
                dst, name = os.path.split(self.logdir)
                dst = os.path.join(dst, "child_runs", name)
                os.makedirs(os.path.split(dst)[0], exist_ok=True)
                try:
                    os.rename(self.logdir, dst)
                except FileNotFoundError:
                    pass


class LoRACallback(Callback):
    def __init__(self, save_every_n_epochs=10, save_dir="lora_weights", style_id="default"):
        super().__init__()
        self.save_every_n_epochs = save_every_n_epochs
        self.save_dir = save_dir
        self.style_id = style_id
        
    def on_train_epoch_end(self, trainer, pl_module):
        if hasattr(pl_module, 'use_lora') and pl_module.use_lora:
            current_epoch = trainer.current_epoch
            if (current_epoch + 1) % self.save_every_n_epochs == 0:
                save_path = os.path.join(self.save_dir, f"{self.style_id}", f"{self.style_id}_epoch_{current_epoch+1}.pth")
                
                pl_module.save_style_lora(save_path)
                print(f"Saved LoRA weights for style '{self.style_id}' at epoch {current_epoch+1} to {save_path}")


class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True, train=True, batch_size=1):
        super().__init__()
        self.batch_freq = batch_frequency
        self.batch_size = batch_size
        if not train:
            self.batch_freq = 1000000
        self.max_images = max_images
        self.logger_log_images = {
            pl.loggers.WandbLogger: self._wandb,
            pl.loggers.TestTubeLogger: self._testtube,
        }
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp

    @rank_zero_only
    def _wandb(self, pl_module, images, batch_idx, split):
        raise ValueError("No way wandb")
        grids = dict()
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grids[f"{split}/{k}"] = wandb.Image(grid)
        pl_module.logger.experiment.log(grids)

    @rank_zero_only
    def _testtube(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid+1.0)/2.0 # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=self.batch_size, padding=0)

            grid = (grid+1.0)/2.0 # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0,1).transpose(1,2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid*255).astype(np.uint8)
            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                k,
                global_step,
                current_epoch,
                batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

    def log_img(self, pl_module, batch, batch_idx, split="train"):
        

        if (self.check_frequency(batch_idx) and  # batch_idx % self.batch_freq == 0
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, pl_module=pl_module)
                
            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, batch_idx):
        if (batch_idx % self.batch_freq) == 0 or (batch_idx in self.log_steps):
            try:
                self.log_steps.pop(0)
            except IndexError:
                pass
            return True
        return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        print("on_train_batch_end!!!!!!!!!!!!")
        self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        print("on_validation_batch_end!!!!!!!!!!!!")
        self.log_img(pl_module, batch, batch_idx, split="val")



if __name__ == "__main__":
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    # add cwd for convenience and to make classes in this file available when
    # running as `python main.py`
    # (in particular `main.DataModuleFromConfig`)
    sys.path.append(os.getcwd())

    parser = get_parser()
    parser = Trainer.add_argparse_args(parser)

    opt, unknown = parser.parse_known_args()
    if opt.name and opt.resume:
        raise ValueError(
            "-n/--name and -r/--resume cannot be specified both."
            "If you want to resume training in a new log folder, "
            "use -n/--name in combination with --resume_from_checkpoint"
        )
    if opt.resume:
        if not os.path.exists(opt.resume):
            raise ValueError("Cannot find {}".format(opt.resume))
        if os.path.isfile(opt.resume):
            paths = opt.resume.split("/")
            idx = len(paths)-paths[::-1].index("logs")+1
            logdir = "/".join(paths[:idx])
            ckpt = opt.resume
        else:
            assert os.path.isdir(opt.resume), opt.resume
            logdir = opt.resume.rstrip("/")
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

        opt.resume_from_checkpoint = ckpt
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs+opt.base
        _tmp = logdir.split("/")
        nowname = _tmp[_tmp.index("logs")+1]
    else:
        if opt.name:
            name = "_"+opt.name
        elif opt.base:
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_"+cfg_name
        else:
            name = ""
        nowname = now+name+opt.postfix
        logdir = os.path.join("logs", nowname)

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    seed_everything(opt.seed)

    try:
        # init and save configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        lightning_config = config.pop("lightning", OmegaConf.create())
        # merge trainer cli with config
        trainer_config = lightning_config.get("trainer", OmegaConf.create())
        # default to ddp
        trainer_config["distributed_backend"] = "ddp"
        for k in nondefault_trainer_args(opt):
            trainer_config[k] = getattr(opt, k)
        if not "gpus" in trainer_config:
            del trainer_config["distributed_backend"]
            cpu = True
        else:
            gpuinfo = trainer_config["gpus"]
            print(f"Running on GPUs {gpuinfo}")
            cpu = False
        trainer_opt = argparse.Namespace(**trainer_config)
        lightning_config.trainer = trainer_config

        # model
        from style_export import SIZE, install, read_weights
        is_star = config.model.target in ("taming.STAR.STAR.STAR", "taming.STAR.STAR.STAR_wo_PE")
        if is_star and not opt.train:
            if not opt.style_weights or opt.resume or getattr(opt, "resume_from_checkpoint", None):
                raise ValueError("Use --style_weights with an exported style and no resume option")
            params = config.model.params
            if params.get("freeze_decoder") or params.get("remap") or not params.get("use_quantize", True):
                raise ValueError("Expected standard STAR quantization without remapping")
            params.ckpt_path = None
            params.n_embed = SIZE
            for split in ("train", "validation"):
                config.data.params.pop(split, None)
        model = instantiate_from_config(config.model)
        
        if opt.use_lora:
            if hasattr(model, 'use_lora'):
                model.use_lora = True
                model.lora_rank = opt.lora_rank
                model.lora_alpha = opt.lora_alpha
                model.style_id = opt.style_id
                
                from taming.modules.lora import add_lora_to_model
                model.encoder = add_lora_to_model(
                    model.encoder,
                    target_modules=['conv1', 'conv2'],
                    rank=opt.lora_rank,
                    alpha=opt.lora_alpha,
                    prefix=f'style_{opt.style_id}_'
                )
                model.decoder = add_lora_to_model(
                    model.decoder,
                    target_modules=['conv1', 'conv2'],
                    rank=opt.lora_rank,
                    alpha=opt.lora_alpha,
                    prefix=f'style_{opt.style_id}_'
                )
                
                if model.jepa_on:
                    model.target_encoder = add_lora_to_model(
                        model.target_encoder,
                        target_modules=['conv1', 'conv2'],
                        rank=opt.lora_rank,
                        alpha=opt.lora_alpha,
                        prefix=f'style_{opt.style_id}_'
                    )


                if opt.expand_style and opt.train:
                    original_weight = model.quantize.embedding.weight.data.clone()
                    original_size = model.quantize.embedding.num_embeddings
                    
                    model.quantize.embedding = torch.nn.Embedding(
                        model.quantize.embedding.num_embeddings + 1024,
                        model.quantize.embedding.embedding_dim
                    )
                    # print(model.quantize_coarse.embedding.weights.shape)
                    # exit()
                    with torch.no_grad():
                        model.quantize.embedding.weight.data[:original_size] = original_weight

                    # 
                    for name, param in model.named_parameters():
                        if ('encoder' in name or 'decoder' in name) and 'lora' not in name and 'conv_out' not in name:
                            param.requires_grad = False
                        # if 'CSAttn' in name or 'cross_attention' in name:
                        #     param.requires_grad = False
                        if 'quant_conv' in name:
                            param.requires_grad = False
                    print('注意冻结了除LoRA外的所有参数!!!!!!!!!!!!')
                        # if 'lora' not in name and 'conv_out' not in name:
                        #     param.requires_grad = False

                    # exit()
                    def freeze_original_embeddings():
                        def set_embedding_grad(embedding, original_size):
                            embedding.weight.register_hook(
                                lambda grad: torch.cat([
                                    torch.zeros_like(grad[:original_size]),
                                    grad[original_size:]
                                ])
                            )
                        
                        set_embedding_grad(model.quantize.embedding, original_size)
                    
                    freeze_original_embeddings()
 
                if not opt.train and not is_star:
                    
                    lora_path = os.path.join(opt.lora_save_dir, opt.style_id)
                    with open(opt.base[0], 'r', encoding='utf-8') as file:
                        config_fyj = yaml.safe_load(file)

                    ckpt_path = config_fyj['model']['params']['ckpt_path']
                    print(f"ckpt_path: {ckpt_path}")

                    if 'epoch=' in ckpt_path:
                        epoch_part = ckpt_path.split('epoch=')[1]
                        epoch_num = int(epoch_part.split('-')[0])+1
                    else:
                        raise ValueError("No epoch number found in LoRA ckpt_path.")
                    lora_name = opt.style_id+'_epoch_'+str(epoch_num)+'.pth'

                    selected_file = os.path.join(lora_path, lora_name)
                    print(f"Found latest LoRA weights: {selected_file}")

                    if selected_file:
                        print(f"Loading LoRA weights from: {selected_file}")
                        ckpt = torch.load(selected_file, map_location='cpu')
                        if 'state_dict' in ckpt: 
                            ckpt = ckpt['state_dict']

                        load_result = model.load_state_dict(ckpt, strict=False)
                print(f"LoRA enabled with rank={opt.lora_rank}, alpha={opt.lora_alpha}, style_id='{opt.style_id}'")
            else:
                print("Warning: Model does not support LoRA. Please use VQModel_f16_32_e256_256 or similar LoRA-enabled model.")

        if is_star and not opt.train:
            install(model, read_weights(opt.style_weights), opt.style_id)

        trainer_kwargs = dict()
        default_logger_cfgs = {
            "wandb": {
                "target": "pytorch_lightning.loggers.WandbLogger",
                "params": {
                    "name": nowname,
                    "save_dir": logdir,
                    "offline": opt.debug,
                    "id": nowname,
                }
            },
            "testtube": {
                "target": "pytorch_lightning.loggers.TestTubeLogger",
                "params": {
                    "name": "testtube",
                    "save_dir": logdir,
                }
            },
        }
        default_logger_cfg = default_logger_cfgs["testtube"]
        logger_cfg = lightning_config.logger or OmegaConf.create()
        logger_cfg = OmegaConf.merge(default_logger_cfg, logger_cfg)
        trainer_kwargs["logger"] = instantiate_from_config(logger_cfg)

        default_modelckpt_cfg = {
            "target": "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",#"pytorch_lightning.callbacks.ModelCheckpoint",
            "params": {
                "dirpath": ckptdir,
                "filename": "{epoch:06}",
                "verbose": True,
                "save_last": True,
                "monitor": "val/aeloss_epoch",
#                 "monitor": "val/loss",
                "save_top_k": 3,

                # "every_n_epochs": 1,
                # # "monitor": epoch,
                # # "mode": max,
                # "save_top_k": -1,
            }
        }

        if hasattr(model, "monitor"):
            print(f"Monitoring {model.monitor} as checkpoint metric.")
            default_modelckpt_cfg["params"]["monitor"] = model.monitor
            default_modelckpt_cfg["params"]["save_top_k"] = 3

        modelckpt_cfg = lightning_config.modelcheckpoint or OmegaConf.create()
        modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, modelckpt_cfg)
        # modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, every_modelckpt_cfg, modelckpt_cfg)
        trainer_kwargs["checkpoint_callback"] = instantiate_from_config(modelckpt_cfg)

        # add callback which sets up log directory
        default_callbacks_cfg = {
            "setup_callback": {
                "target": "main.SetupCallback",
                "params": {
                    "resume": opt.resume,
                    "now": now,
                    "logdir": logdir,
                    "ckptdir": ckptdir,
                    "cfgdir": cfgdir,
                    "config": config,
                    "lightning_config": lightning_config,
                }
            },
            "image_logger": {
                "target": "main.ImageLogger",
                "params": {
                    "batch_frequency": 750,
                    "max_images": 256,
                    "clamp": True,
                    "train": opt.train,
                    "batch_size": config.data.params.batch_size,
                }
            },
            "learning_rate_logger": {
                "target": "main.LearningRateMonitor",
                "params": {
                    "logging_interval": "step",
                    #"log_momentum": True
                }
            },
            "ModelCheckpoint": {
                "target": "pytorch_lightning.callbacks.ModelCheckpoint",
                "params": {
                    "dirpath": ckptdir,
                    # "filename": "{epoch:06}",
                    "verbose": True,
                    "save_last": True,
    #                 "monitor": "val/aeloss_epoch",
    # #                 "monitor": "val/loss",
    #                 "save_top_k": 3,

                    "every_n_epochs": 1,
                    "save_top_k": -1,
                }
            },
        }
        
        if opt.use_lora:
            lora_save_dir = opt.lora_save_dir
            os.makedirs(lora_save_dir, exist_ok=True)
            default_callbacks_cfg["lora_callback"] = {
                "target": "main.LoRACallback",
                "params": {
                    "save_every_n_epochs": opt.save_lora_every,
                    "save_dir": lora_save_dir,
                    "style_id": opt.style_id,
                }
             }

        callbacks_cfg = lightning_config.callbacks or OmegaConf.create()
        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]

        trainer = Trainer.from_argparse_args(trainer_opt, **trainer_kwargs)
        # data
        data = instantiate_from_config(config.data)

        data.prepare_data()
        data.setup()

        # configure learning rate
        bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
        if not cpu:
            if isinstance(lightning_config.trainer.gpus, str):
                ngpu = len(lightning_config.trainer.gpus.strip(",").split(','))
            else:
                ngpu = lightning_config.trainer.gpus if lightning_config.trainer.gpus > 0 else 1
        else:
            ngpu = 1
        accumulate_grad_batches = lightning_config.trainer.accumulate_grad_batches or 1
        print(f"accumulate_grad_batches = {accumulate_grad_batches}")
        lightning_config.trainer.accumulate_grad_batches = accumulate_grad_batches
        model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
        print("Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
            model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))

        

        # allow checkpointing via USR1
        def melk(*args, **kwargs):
            # run all checkpoint hooks
            if trainer.global_rank == 0:
                print("Summoning checkpoint.")
                print("**************************************************************save!!!!")
                ckpt_path = os.path.join(ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)

        def divein(*args, **kwargs):
            if trainer.global_rank == 0:
                import pudb; pudb.set_trace()

        import signal
        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)

        if opt.train:
            try:
                begin_train_time = time.time()
                trainer.fit(model, data)
                end_train_time = time.time()
                if opt.use_lora and hasattr(model, 'use_lora') and model.use_lora:
                    final_lora_save_dir = os.path.join(logdir, opt.lora_save_dir, opt.style_id)
                    os.makedirs(final_lora_save_dir, exist_ok=True)
                    final_save_path = os.path.join(final_lora_save_dir, f"{opt.style_id}_final.pth")
                    model.save_style_lora(final_save_path)
                    print(f"Training completed! Final LoRA weights saved to {final_save_path}")

                total_seconds = end_train_time - begin_train_time
                print(f"{time.strftime('%H:%M:%S', time.gmtime(total_seconds))} (Total Seconds: {total_seconds:.2f})")
            except Exception:
                melk()
                raise

        if not opt.no_test and not trainer.interrupted:
            if is_star and opt.train:
                if not (opt.use_lora and opt.expand_style and hasattr(model, "use_lora")):
                    raise ValueError("No new style block to test. Use --no-test True for base training.")
                q = model.quantize
                if q.remap is not None or len(q.embedding.weight) != original_size + SIZE:
                    raise ValueError("Unexpected expanded codebook")
                q.embedding = torch.nn.Embedding.from_pretrained(
                    q.embedding.weight[original_size:].detach().clone(), freeze=True)
                q.n_e = q.re_embed = SIZE
            device = "cpu" if cpu else "cuda:" + str(trainer_config["gpus"]).split(",")[0] if isinstance(trainer_config["gpus"], str) else "cuda:0"

            model = model.to(device)
            model.eval()
            begin_time = time.time()

            loader = DataLoader(data.datasets["test"], batch_size=data.batch_size,collate_fn=custom_collate)
            for batch_idx, batch in enumerate(loader):
                print('Testing', batch_idx, '/', len(loader))
                ### Log images ###
                with torch.no_grad():
                    log = model.log_images(batch)
                root = os.path.join(logdir, "images", 'test')
                os.makedirs(root, exist_ok=True)

                for k in log.keys(): # k=vis
                    image = None
                    grid = torchvision.utils.make_grid(log[k], nrow=data.batch_size, padding=0)
                    grid = (grid+1.0)/2.0 # -1,1 -> 0,1; c,h,w
                    grid = torch.clip(grid, 0, 1)
                    grid = grid.transpose(0,1).transpose(1,2).squeeze(-1)
                    grid = grid.detach().cpu().numpy()
                    grid = (grid*255).astype(np.uint8)
                    if image is None:
                        image = grid
                    else:
                        image = np.concatenate((image, grid), 0)

                    filename = os.path.basename(batch['file_path_'][0].split(" ")[0])

                    path = os.path.join(root, filename)
                    Image.fromarray(image).save(path)
                    
                del log
                if batch_idx>1000:
                    break
            
            print("Time:", time.time()-begin_time)
               
                    
    except Exception:
        if opt.debug and trainer.global_rank==0:
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        # move newly created debug project to debug_runs
        if opt.debug and not opt.resume and trainer.global_rank==0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
