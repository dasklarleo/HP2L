from pathlib import Path
from shutil import rmtree
from datetime import timedelta

from transformer_maskgit.optimizer import get_optimizer
from transformers import BertTokenizer, BertModel

from eval import evaluate_internal, plot_roc, accuracy, sigmoid, bootstrap, compute_cis
from sklearn.metrics import classification_report, confusion_matrix, multilabel_confusion_matrix, f1_score, accuracy_score


import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
import gc

from data import CTReportDataset, MultiMR_ReportDataset
from data_inference import CTReportDatasetinfer, MultiMR_ReportDataset_Infer, Disease_Book

import numpy as np
import pandas as pd
from tqdm import tqdm


from einops import rearrange
import accelerate
from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.utils import InitProcessGroupKwargs

import math
import torch.optim.lr_scheduler as lr_scheduler
from ct_clip import CTCLIP
import os
import time
import shutil
from ct_clip.multilabel_tree_cls import TextGuideImageClassifier

# LM_PATH = "/data/xintong/Projects/LargeModel/ctclip/models/BiomedVLP-CXR-BERT-specialized/"
# LM_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/BiomedVLP-CXR-BERT-specialized/"
LM_PATH = "/data/xintong/Projects/LargeModel/Models/chinese_rbtl3_pytorch/"
# LM_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/chinese_rbtl3_pytorch/"
# LM_PATH = "/data/xintong/Projects/LargeModel/Models/mc-bert/"

# helpers


def apply_softmax(array):
    """
    Applies softmax function to a torch array.

    Args:
        array (torch.Tensor): Input tensor array.

    Returns:
        torch.Tensor: Tensor array after applying softmax.
    """
    softmax = torch.nn.Softmax(dim=0)
    softmax_array = softmax(array)
    return softmax_array


def apply_sigmoid(array):

    sigmoid = torch.nn.Sigmoid()
    sigmoid_array = sigmoid(array)
    return sigmoid_array


def tensor_to_nifti(tensor, path, affine=np.eye(4)):
    """
    Save tensor as a NIfTI file.

    Args:
        tensor (torch.Tensor): The input tensor with shape (D, H, W) or (C, D, H, W).
        path (str): The path to save the NIfTI file.
        affine (np.ndarray, optional): The affine matrix for the NIfTI file. Defaults to np.eye(4).
    """

    tensor = tensor.cpu()

    if tensor.dim() == 4:
        # Assume single channel data if there are multiple channels
        if tensor.size(0) != 1:
            print("Warning: Saving only the first channel of the input tensor")
        tensor = tensor.squeeze(0)
    tensor = tensor.swapaxes(0, 2)
    numpy_data = tensor.detach().numpy().astype(np.float32)
    nifti_img = nib.Nifti1Image(numpy_data, affine)
    nib.save(nifti_img, path)


def exists(val):
    return val is not None


def noop(*args, **kwargs):
    pass


def cycle(dl):
    while True:
        for data in dl:
            yield data


def yes_or_no(question):
    answer = input(f'{question} (y/n) ')
    return answer.lower() in ('yes', 'y')


def accum_log(log, new_logs):
    for key, new_value in new_logs.items():
        old_value = log.get(key, 0.)
        log[key] = old_value + new_value
    return log


class CosineAnnealingWarmUpRestarts(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, T_0, T_mult=1, eta_max=0.1, T_warmup=10000, gamma=1.0, last_epoch=-1):
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_max = eta_max
        self.T_warmup = T_warmup
        self.gamma = gamma
        self.T_cur = 0
        self.lr_min = 0
        self.iteration = 0

        super(CosineAnnealingWarmUpRestarts, self).__init__(
            optimizer, last_epoch)

    def get_lr(self):
        if self.iteration < self.T_warmup:
            lr = self.eta_max * self.iteration / self.T_warmup
        else:
            self.T_cur = self.iteration - self.T_warmup
            T_i = self.T_0
            while self.T_cur >= T_i:
                self.T_cur -= T_i
                T_i *= self.T_mult
                self.lr_min = self.eta_max * (self.gamma ** self.T_cur)
            lr = self.lr_min + 0.5 * (self.eta_max - self.lr_min) * \
                (1 + math.cos(math.pi * self.T_cur / T_i))

        self.iteration += 1
        return [lr for _ in self.optimizer.param_groups]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        self._update_lr()
        self._update_T()

    def _update_lr(self):
        self.optimizer.param_groups[0]['lr'] = self.get_lr()[0]

    def _update_T(self):
        if self.T_cur == self.T_0:
            self.T_cur = 0
            self.lr_min = 0
            self.iteration = 0
            self.T_0 *= self.T_mult
            self.eta_max *= self.gamma


class CTClipTrainer(nn.Module):
    def __init__(
        self,
        CTClip: CTCLIP,
        *,
        num_train_steps,
        batch_size,
        data_train="train",
        data_valid="valid",
        reports_file_train="data_reports.xslx",
        reports_file_valid="data_reports.xslx",
        labels_file_train="train_labels.csv",
        labels_file_valid="val_labels.csv",
        tokenizer=None,
        text_encoder=None,
        lr=1.25e-6,
        wd=1e-6,
        max_grad_norm=0.5,
        save_results_every=1000,
        save_model_every=1000,
        results_folder='/shares/menze.dqbm.uzh/ihamam/ctclip/',
        num_workers=8,
        accelerate_kwargs: dict = dict(),
    ):
        super().__init__()
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        kwargs = InitProcessGroupKwargs(timeout=timedelta(seconds=36000))
        self.accelerator = Accelerator(
            kwargs_handlers=[ddp_kwargs, kwargs], **accelerate_kwargs)
        self.CTClip = CTClip

        if tokenizer != None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = BertTokenizer.from_pretrained(
                LM_PATH, do_lower_case=True)
        if text_encoder != None:
            self.text_encoder = text_encoder
        else:
            self.text_encoder = BertModel.from_pretrained(LM_PATH)

        self.register_buffer('steps', torch.Tensor([0]))

        self.num_train_steps = num_train_steps
        self.batch_size = batch_size

        all_parameters = set(CTClip.parameters())

        self.optim = get_optimizer(all_parameters, lr=lr, wd=wd)

        self.max_grad_norm = max_grad_norm
        self.lr = lr
        # Load the pre-trained weights
        # self.ds = CTReportDataset(data_folder=data_train, csv_file=reports_file_train)
        self.ds = MultiMR_ReportDataset(
            data_folder=data_train, data_list_file=reports_file_train, label_file=labels_file_train)

        # self.valid_ds = CTReportDatasetinfer(data_folder=data_valid, csv_file=reports_file_valid, labels=labels)
        self.valid_ds = MultiMR_ReportDataset_Infer(
            data_folder=data_valid, data_list_file=reports_file_valid, label_file=labels_file_valid)

        self.dl = DataLoader(
            self.ds,
            num_workers=num_workers,
            batch_size=self.batch_size,
            shuffle=True,
        )

        self.valid_dl = DataLoader(
            self.valid_ds,
            num_workers=num_workers,
            batch_size=1,
            shuffle=True,
        )

        # prepare with accelerator
        self.dl_iter = cycle(self.dl)
        self.valid_dl_iter = cycle(self.valid_dl)
        self.device = self.accelerator.device
        self.CTClip.to(self.device)
        # self.classifier = TextGuideImageClassifier(
        #     self.CTClip.dim_image, self.CTClip.dim_text, self.tokenizer, self.text_encoder, self.device, num_heads=8)
        # self.classifier.to(self.device)
        print('Devices:', self.device)

        (
            self.dl_iter,
            self.valid_dl_iter,
            self.CTClip,
            self.optim,
        ) = self.accelerator.prepare(
            self.dl_iter,
            self.valid_dl_iter,
            self.CTClip,
            self.optim,
        )

        self.save_model_every = save_model_every
        self.save_results_every = save_results_every

        self.results_folder = Path(results_folder)

        # and yes_or_no('do you want to clear previous experiment checkpoints and results?'):
        # if len([*self.results_folder.glob('**/*')]) > 0:
        #     rmtree(str(self.results_folder))

        self.results_folder.mkdir(parents=True, exist_ok=True)

    def save(self, path):
        if not self.accelerator.is_local_main_process:
            return

        pkg = dict(
            model=self.accelerator.get_state_dict(self.CTClip),
            optim=self.optim.state_dict(),
        )
        torch.save(pkg, path)

    def load(self, path):
        path = Path(path)
        assert path.exists()
        pkg = torch.load(path)

        CTClip = self.accelerator.unwrap_model(self.CTClip)
        CTClip.load_state_dict(pkg['model'])

        self.optim.load_state_dict(pkg['optim'])

    def print(self, msg):
        self.accelerator.print(msg)

    @property
    def is_main(self):
        return self.accelerator.is_main_process

    def train_step(self):
        device = self.device

        steps = int(self.steps.item())

        self.CTClip.train()

        # logs
        logs = {}

        # update CTClip model
        video, text, targets = next(self.dl_iter)
        print(video.shape)
        device = self.device
        video = video.to(device)
        targets = targets.to(device)
        mask = torch.ones((video.shape[0], video.shape[2])).bool().to(device)
        #text = text.to(device)
        text = list(text)
        text_tokens = self.tokenizer(
            text, return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)

        #video = video
        with self.accelerator.autocast():
            loss = self.CTClip(
                text_tokens, video, return_loss=True, device=device, targets=targets)

        self.accelerator.backward(loss)
        accum_log(logs, {'loss': loss.item()})
        if exists(self.max_grad_norm):
            self.accelerator.clip_grad_norm_(
                self.CTClip.parameters(), self.max_grad_norm)

        self.optim.step()
        self.optim.zero_grad()
        self.print(
            f"{steps}: Loss: {logs['loss']:.6f}")
        with open(f'{self.results_folder}/log.txt', 'a+') as f:
            f.write(
                f"{steps}: loss: {logs['loss']}\n")

        # if self.is_main and not (steps % self.save_results_every):
        if False:
            with torch.no_grad():
                pathologies = self.valid_ds.level_diseases+['其他疾病']

                # models_to_evaluate = ((self.CTClip, str(steps)),)
                model = self.CTClip
                classifier = self.classifier

                # for model, filename in models_to_evaluate:
                logs['f1_scores'] = np.zeros(len(pathologies))
                logs['acc_scores'] = np.zeros(len(pathologies))
                total_valset = len(self.valid_ds)
                for iter_num, sub_valset in ((0, range(900)), (1, range(900, total_valset))):
                    # total_valset=100
                    # for iter_num, sub_valset in ((0, range(50)), (1, range(50, 100))):
                    sub_rate = len(sub_valset)/total_valset
                    model.eval()
                    classifier.eval()
                    predictedall = []
                    realall = []

                    val_cases = []
                    # Fast inference on 100 images
                    print("=== Validating ===")
                    for i in tqdm(sub_valset):
                        valid_data, text, onehotlabels, name_acc = next(
                            self.valid_dl_iter)
                        valid_data = valid_data.to(device)

                        if "module" in model.__dict__:
                            model = model.module
                            classifier = classifier.module

                        # plotdir = str(self.results_folder / f'CTClip_{steps}')
                        # plotdir = plotdir + "/"
                        plotdir = str(self.results_folder / 'Validation')
                        Path(plotdir).mkdir(parents=True, exist_ok=True)

                        # sigmoid
                        # text = [p+'。'+Disease_Book[p] for p in pathologies]
                        text_tokens = self.tokenizer(
                            'MR Brain', return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
                        img_embeds = model(
                            text_tokens, valid_data,  device=device)
                        probs = classifier(img_embeds)
                        # print('Validation Output:', output.shape)
                        predictedlabels = probs.detach().cpu().numpy()
                        # print('Pred Prob: ', predictedlabels)

                        other = 0 if predictedlabels.any() else 1
                        predictedlabels = np.append(predictedlabels, other)
                        predictedall.append(predictedlabels)
                        onehotlabels = onehotlabels.detach().cpu().numpy()[0]
                        other = 0 if onehotlabels.any() else 1
                        onehotlabels = np.append(onehotlabels, other)
                        realall.append(onehotlabels)
                        val_cases.append(name_acc[0])
                        # Print and save classification report
                    realall = np.array(realall)
                    predictedall = np.array(predictedall)

                    pf = pd.DataFrame(predictedall, columns=pathologies)
                    pf.insert(0, 'case', val_cases)

                    dfs = evaluate_internal(
                        predictedall, realall, pathologies, plotdir)
                    realall = np.rint(realall).astype(int)
                    predictedall = np.rint(predictedall).astype(int)

                    # print('Test F1 Accuracy: ', f1_score(
                    #     realall, predictedall, average='micro'))
                    # print('Test Flat Accuracy: ', accuracy_score(
                    #     realall.flatten(), predictedall.flatten()), '\n')

                    scores1 = [f1_score(realall[:, i], predictedall[:, i], average='binary')
                               for i in range(len(pathologies))]
                    pf.loc[len(pf)] = ['F1_Score']+scores1
                    logs['f1_scores'] += np.array(scores1)*sub_rate

                    scores2 = [round(accuracy_score(realall[:, i].flatten(), predictedall[:, i].flatten()), 3)
                               for i in range(len(pathologies))]
                    pf.loc[len(pf)] = ['Accuracy']+scores2
                    logs['acc_scores'] += np.array(scores2)*sub_rate

                    pf.to_excel(
                        f'{plotdir}/pred_prob{iter_num}.xlsx', index=False)

                logs['f1_scores'] = np.round(logs['f1_scores'], 3)
                logs['acc_scores'] = np.round(logs['acc_scores'], 3)
                f1_log = dict(zip(pathologies, logs['f1_scores']))
                print('Test F1 Score: ', f1_log)
                logs['F1_mean'] = np.mean(scores1)
                acc_log = dict(zip(pathologies, logs['acc_scores']))
                print('Test Accuracy: ', acc_log)
                logs['Accuracy_mean'] = np.mean(scores2)
                with open(f'{self.results_folder}/log.txt', 'a+') as f:
                    f.write(f'Test F1 Score: {f1_log}\n')
                    f.write(f'Test Accuracy: {acc_log}\n')

                writer = pd.ExcelWriter(
                    f'{plotdir}/ROC_AUC.xlsx', engine='xlsxwriter')

                dfs.to_excel(writer, sheet_name='Sheet1', index=False)

                writer.close()

        # save model every so often
        if self.is_main and not (steps % self.save_model_every):
            model_save = self.accelerator.unwrap_model(self.CTClip)
            state_dict = model_save.state_dict()
            model_path = str(self.results_folder / 'CTClip.latest.pt')

            self.accelerator.save(state_dict, model_path)

            self.print(f'{steps}: saving model to {str(self.results_folder)}')

        self.steps += 1
        return logs

    def train(self, log_fn=noop):
        best_loss = float('inf')
        best_scores = [0., 0.]
        while self.steps < self.num_train_steps:
            t = time.time()
            logs = self.train_step()
            log_fn(logs)
            gc.collect()
            torch.cuda.empty_cache()
            # print('time {}: {:.4f}s'.format(self.steps.item(), time.time() - t))
            # with open(f'{self.results_folder}/log.txt', 'a+') as f:
            #     f.write('time {}: {:.4f}s\n'.format(
            #         self.steps, time.time() - t))

            if not (self.results_folder / 'CTClip.latest.pt').exists():
                continue
            # f1_mean = logs.get('F1_mean', 0.)
            # acc_mean = logs.get('Accuracy_mean', 0.)
            if logs['loss'] < best_loss:
                # if f1_mean > best_scores[0]:
                shutil.copyfile(str(self.results_folder / 'CTClip.latest.pt'),
                                str(self.results_folder / 'CTClip.best.pt'))
                with open(f'{self.results_folder}/log.txt', 'a+') as f:
                    f.write(f'Best Checkpoint: {self.steps.item()}')
                    best_loss = logs['loss']

        self.print('training complete')
