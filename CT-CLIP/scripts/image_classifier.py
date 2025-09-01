import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import tqdm
from data import CTReportDataset, MultiMR_ReportDataset
from data_inference import CTReportDatasetinfer, MultiMR_ReportDataset_Infer
from sampler import disease_index, EpochConcateSampler_balance
from transformer_maskgit import CTViT
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel
from ct_clip import CTCLIP, CTSigLIP
import torch.nn.functional as F
from src.args import parse_arguments
from src.models.utils import cosine_lr, torch_load, LabelSmoothing
from ct_clip.multilabel_tree_cls import MR_Brain_Disease_Tree, brain_disease_dict, ImageClassifier, ResNetClassifier
# from ct_clip.multilabel_tree_cls_detail import MR_Brain_Disease_Tree, TextGuideImageClassifier
import numpy as np
from pathlib import Path
import pandas as pd
import shutil
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel
from ct_vocabfine_train import smooth_gt_label

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

tree = MR_Brain_Disease_Tree(brain_disease_dict)
# pathologies_all = [n for n, _ in tree.path_name_label.values()]
pathologies_all = tree.disease_labels.keys()

# LM_PATH = "/data/xintong/Projects/LargeModel/Models/chinese_rbtl3_pytorch/"
LM_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/chinese_rbtl3_pytorch/"


def get_text_features(text_encoder, text_list, tokenizer, device, max_length=128):
    # text_token =  tokenizer(list(text_list),add_special_tokens=True,max_length=max_length,pad_to_max_length=True,return_tensors='pt').to(device=device)
    target_tokenizer = tokenizer(list(text_list), padding='max_length',
                                 truncation=True, max_length=max_length, return_tensors="pt").to(device)
    # text_features = text_encoder.encode_text(text_token)
    text_features = text_encoder(
        input_ids=target_tokenizer['input_ids'], attention_mask=target_tokenizer['attention_mask'])  # (**encoded_inputs)
    text_features = text_features.last_hidden_state[:, 0, :]
    # text_features = F.normalize(text_features, dim=-1)
    return text_features


def get_lr(optimizer):
    # Function to get the current learning rate of the optimizer
    for param_group in optimizer.param_groups:
        return param_group['lr']


logs = {}


def validating(classifier, valid_ds, valid_dl, device, results_folder, best_auc, text_features):
    print("=== Validating ===")
    with torch.no_grad():
        pathologies = valid_ds.level_diseases+['其他疾病']

        classifier.eval()
        predictedall = []
        realall = []
        proball = []

        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):
            torch.cuda.empty_cache()

            valid_data, _, onehotlabels, name_acc = batch
            # if not onehotlabels.any():
            #     continue

            valid_data = valid_data.to(device)

            if "module" in classifier.__dict__:
                classifier = classifier.module

            plotdir = str(results_folder / 'Validation')
            Path(plotdir).mkdir(parents=True, exist_ok=True)

            # sigmoid
            # probs = classifier(valid_data, text_features)
            probs = classifier(valid_data)

            # print('Validation Output:', output.shape)
            predictedlabels = probs.detach().cpu().numpy()[0]
            # print('Pred Prob: ', predictedlabels)
            onehotlabels = onehotlabels.detach().cpu().numpy()[0]
            onehotlabels=smooth_gt_label(predictedlabels, onehotlabels)

            other = 1-predictedlabels.max()
            predictedlabels = np.append(predictedlabels, other)
            predictedall.append(predictedlabels)
            
            other = 0 if onehotlabels.any() else 1
            onehotlabels = np.append(onehotlabels, other)
            realall.append(onehotlabels)
            # Print and save classification report
        dfs = pd.DataFrame(proball, columns=['case']+pathologies[:-1])
        dfs.to_excel(f'{plotdir}/probs.xlsx', index=False)
        proball = []
        
        realall = np.array(realall)
        predictedall = np.array(predictedall)

        dfs = evaluate_internal(predictedall, realall, pathologies, plotdir)

        realall = np.rint(realall).astype(int)
        predictedall = np.rint(predictedall).astype(int)

        auc = np.round(dfs.iloc[0].to_numpy(), 4)
        auc_log = dict(zip(pathologies, auc))
        mean_auc = np.mean(auc[:-1])
        print('AUC:', mean_auc, auc_log)
        if mean_auc > best_auc:
            with open(f'{results_folder}/log.txt', 'a+') as f:
                f.write(f'AUC Score: {auc_log}\n')

            writer = pd.ExcelWriter(
                f'{plotdir}/ROC_AUC.xlsx', engine='xlsxwriter')
            dfs.iloc[0] = auc * 100
            dfs.to_excel(writer, sheet_name='Sheet1', index=False)
            writer.close()

        return mean_auc


def init_model(args, device):
    # Initialize image encoder model
    image_encoder = CTViT(
        dim=512,
        codebook_size=8192,
        image_size=256,
        patch_size=32,
        temporal_patch_size=6,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
        channels=args.modal_channels)

    # Initialize Classifier
    classifier = ImageClassifier(image_encoder,
                                 # 6*8*8*512 (48/3, 256/32)
                                 #  dim_image=196608,
                                 dim_image=262144,
                                 dim_latent=512,
                                 device=device, num_heads=8)
    if hasattr(args, 'cls_pretrained'):
        print('Load Classifier Pretrained')
        classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))
    classifier.to(device)
    
    tokenizer = BertTokenizer.from_pretrained(LM_PATH, do_lower_case=True)
    text_encoder = BertModel.from_pretrained(LM_PATH).to(device)

    return tokenizer, text_encoder, classifier


def init_resnet(args, device):
    config = {'input_D': 48,
              'input_H': 256,
              'input_W': 256,
              'out_feature': 1024,
              'd_model': 1024,
              'no_cuda': False,
              'model_depth': 34,
              'model_type': 'resnet',
              'resnet_shortcut': 'B',
              'pretrain_path': 'None',
              'gpu_id': 0,
              'in_channels': 5, }

    classifier = ResNetClassifier(config, device=device)
    if hasattr(args, 'cls_pretrained'):
        print('Load Classifier Pretrained')
        classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))
    classifier.to(device)

    tokenizer = BertTokenizer.from_pretrained(LM_PATH, do_lower_case=True)
    text_encoder = BertModel.from_pretrained(LM_PATH).to(device)

    return tokenizer, text_encoder, classifier


def train(args):
    print('=== Image Classifier Training ===')
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, classifier = init_model(args, device)
    # tokenizer, text_encoder, classifier = init_resnet(args, device)
    text_features = get_text_features(
        text_encoder, pathologies_all, tokenizer, device, max_length=128)

    index_dict, neg_dict = disease_index(args.labels_file_train,tree)
    sampler = EpochConcateSampler_balance(args.epochs, index_dict, neg_dict)
    ds = MultiMR_ReportDataset(data_folder=args.data_train, data_list_file=args.reports_file_train,
                               label_file=args.labels_file_train, modal_channels=args.modal_channels)
    dl = DataLoader(ds, num_workers=8,batch_size=args.batch_size, sampler=sampler)
    num_batches = len(dl)

    valid_ds = MultiMR_ReportDataset_Infer(data_folder=args.data_valid, data_list_file=args.reports_file_valid, 
                                           label_file=args.labels_file_valid, modal_channels=args.modal_channels)
    valid_dl = DataLoader(valid_ds, num_workers=8, batch_size=1, shuffle=False)

    # devices = list(range(torch.cuda.device_count()))
    # print('Using devices', devices)
    # model = torch.nn.DataParallel(model, device_ids=devices)

    params = [p for p in classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    # scheduler = cosine_lr(optimizer, args.lr,
    #                       args.warmup_length, args.epochs * num_batches)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_step, gamma=0.9, last_epoch=-1)

    # classifier = torch.nn.DataParallel(classifier, device_ids=[2, 3])

    os.makedirs(args.save, exist_ok=True)
    with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
        f.write(
            f'Finetune and save at: {os.path.basename(args.save)}, Btach size: {args.batch_size}, LR: {args.lr}\n')

    best_auc = 0.5
    auc_mean = 0.0
    # for epoch in range(args.epochs):
    for epoch in range(1):
        # if epoch > 0:
        #     ds.cut_class_num(ds.limit)
        #     dl = DataLoader(ds, num_workers=8,
        #                     batch_size=args.batch_size, shuffle=True)

        for i, batch in enumerate(dl):
            classifier.train()
            start_time = time.time()
            step = i + epoch * num_batches

            inputs, _, labels, _ = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            # text_feat = text_features.unsqueeze(0).repeat(args.batch_size, 1, 1)
            # loss = classifier(inputs, text_feat, return_loss=True, targets=labels)
            # bce_loss = aff_loss = exc_loss = -1
            
            loss, bce_loss, aff_loss, exc_loss=classifier(inputs, return_loss=True, targets=labels)

            optimizer.zero_grad()
            loss = loss.mean()
            loss.backward(retain_graph=True)
            optimizer.step()
            scheduler.step()
            torch.cuda.empty_cache()

            loss_data = loss.item()
            lr_i = get_lr(optimizer)
            batch_time = time.time() - start_time
            percent_complete = 100 * i / len(dl)
            print(
                f"Train Epoch: {epoch} [{percent_complete:.0f}% {i}/{len(dl)}], Batch time {batch_time:.3f}, LR: {lr_i:.6f}, "
                f"Loss: {loss_data:.4f}, BCE loss:{bce_loss:.4f}, Affiliation loss:{aff_loss:.4f}, Exclusive Loss:{exc_loss:.4f}", flush=True
            )
            with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
                f.write(f'Epoch: {epoch}, Btach: {i}, Loss: {loss_data:.6f}\n')

            if step % args.save_every_batch == 0:
                os.makedirs(args.save, exist_ok=True)

                # Access the underlying model to avoid the 'module.' prefix in state_dict keys

                cls_to_save = classifier.module if hasattr(
                    classifier, 'module') else classifier

                # if i == 0 and epoch == 0:
                #     continue

                print('=== Saving model ===')
                # Save the state_dict of the unwrapped model
                # Save classifier
                torch.save(cls_to_save.state_dict(), os.path.join(args.save, f'classifier_latest.pt'))

                auc_mean = validating(
                    classifier, valid_ds, valid_dl, device, Path(args.save), best_auc, text_features=text_features.unsqueeze(0))

                # Update Best model
                if auc_mean > best_auc:
                    best_auc = auc_mean
                    shutil.copyfile(os.path.join(args.save, f'classifier_latest.pt'),
                                    os.path.join(args.save, f'classifier_best.pt'))


class E2E_Args:

    cls_pretrained = "/xintong.wu/Projects/BrainLM/results/image_classifier/classifier_best.pt"
    modal_channels=5
    gpu_id = 0
    lr = 2e-5
    wd = 1e-8
    # warmup_length = 500
    epochs = 500
    data_train = "/Project/MR_BRAIN_LM/project/data"
    data_valid = "/Project/MR_BRAIN_LM/project/data"
    
    reports_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12.xlsx"
    reports_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12.xlsx"
    labels_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12_labels.xlsx"
    labels_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12_labels.xlsx"
    
    batch_size = 2
    save = "/xintong.wu/Projects/BrainLM/results/image_classifier/"
    save_every_batch = 500
    lr_step = 1000


if __name__ == '__main__':
    # args = parse_arguments()
    args = E2E_Args()
    train(args)
