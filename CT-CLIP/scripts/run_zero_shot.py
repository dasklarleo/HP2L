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
from ct_clip.multilabel_tree_cls import MR_Brain_Disease_Tree, TextGuideImageClassifier, ImageClassifier
# from ct_clip.multilabel_tree_cls_detail import MR_Brain_Disease_Tree, TextGuideImageClassifier
import numpy as np
from pathlib import Path
import pandas as pd
import shutil
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal, cal_auc, cal_f1_acc
from os.path import join
import random
from collections import defaultdict
import sys
sys.path.append('/data/xintong/Projects/LargeModel/UniBrain/train')
from ct_clip.multilabel_tree_cls import MR_Brain_Disease_Tree, brain_disease_dict

tree = MR_Brain_Disease_Tree()
level0 = list(brain_disease_dict.keys())
tree.assign_mutually_exclusive(level0[:-1], level0[-1:])
level1 = list(brain_disease_dict['占位性'].keys())
tree.assign_mutually_exclusive(level1[:-1], level1[-1:])

# 预设的疾病
pathologies_all = [n for n, _ in tree.path_name_label.values()]

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

LM_PATH = "/data/xintong/Projects/LargeModel/Models/chinese_rbtl3_pytorch/"
FLAG_PATH = "/data/xintong/maui/MR_BRAIN_LM/project/pretrained_weight/FlagEmbedding/pretrained/bge-large-zh-v1.5/"

# pathologies = list(tree.path_name_label.keys())


def apply_sigmoid(array):

    # array=F.normalize(array.unsqueeze(0))[0]
    sigmoid = torch.nn.Sigmoid()
    sigmoid_array = sigmoid(array)
    return sigmoid_array


def extract_new_diseases(report, new_diseases):
    return [1 if d in report else 0 for d in new_diseases]


def zero_shot(model, tokenizer, gt_diseases, zero_shot_diseases, valid_dl, device, results_folder):
    print("=== Zero Shot ===")
    with torch.no_grad():
        text_tokens = tokenizer(gt_diseases+zero_shot_diseases, return_tensors="pt",
                                padding="max_length", truncation=True, max_length=512).to(device)
        predictall = []
        realall = []

        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):

            valid_data, impress, targets, case = batch
            new_targets = extract_new_diseases(
                impress[0], zero_shot_diseases)
            realall.append([case[0]]+targets[0].tolist() +
                           new_targets+[impress[0]])
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module

            output = model(text_tokens, valid_data,  device=device)
            probs = apply_sigmoid(output)
            predictall.append([case[0]]+probs.detach().cpu().numpy().tolist())
    df = pd.DataFrame(predictall, columns=[
                      'case']+gt_diseases+zero_shot_diseases)
    df.to_excel(join(results_folder, 'zero_shot_probs.xlsx'), index=False)

    df = pd.DataFrame(realall, columns=[
                      'case']+gt_diseases+zero_shot_diseases+['impression'])
    df.to_excel(join(results_folder, 'zero_shot_targets.xlsx'), index=False)


def validating(model, classifier, text_tokens, disease_list, valid_dl, device, results_folder):
    print("=== Classifier ===")
    with torch.no_grad():
        predictall = []
        latents_npy = []

        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):

            valid_data, _, _, case = batch
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module
                classifier = classifier.module

            text_latents, image_latents = model(
                text_tokens, valid_data,  device=device, return_latents=True)
            # if i == 0:
            #     latents_npy = image_latents.detach().cpu().to_numpy()[0]
            #     text_npy = text_latents.detach().cpu().to_numpy()
            # else:
            #     latents_npy = np.concatenate((latents_npy,
            #                                   image_latents.detach().cpu().to_numpy()[0]))

            probs = classifier(image_latents, text_latents)

            predictall.append(
                [case[0]]+probs.detach().cpu().numpy()[0].tolist())
    # np.save(join(results_folder, 'latents.npy'), {
    #         'image': latents_npy, 'text': text_npy})

    df = pd.DataFrame(predictall, columns=['case']+disease_list)
    df.to_excel(join(results_folder, 'probs.xlsx'), index=False)


def image_classify(classifier, disease_list, valid_dl, device, results_folder):
    print("=== Validating ===")
    with torch.no_grad():

        predictall = []
        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):

            valid_data, _, _, case = batch
            valid_data = valid_data.to(device)

            if "module" in classifier.__dict__:
                classifier = classifier.module
            # sigmoid
            probs = classifier(valid_data)
            predictall.append(
                [case[0]]+probs.detach().cpu().numpy()[0].tolist())
    df = pd.DataFrame(predictall, columns=['case']+disease_list)
    df.to_excel(join(results_folder, 'probs.xlsx'), index=False)


def postprocess(prob_file, tree):
    pf = pd.read_excel(prob_file)
    probs = pf.iloc[:, 1:].values
    for i in range(len(tree.level_labels)-1, -1, -1):
        for parent, children in tree.level_labels[i].items():
            children = list(children)
            # 父类=父类和子类中的最大概率
            parent_prob = probs[:, children].max(1)
            probs[:, parent] = np.max((parent_prob, probs[:, parent]), axis=0)

    # 互斥类别：有无异常、肿瘤和其他
    # for xs, ys in tree.mutually_exclusive:
    #     for i in range(probs.shape[0]):
    #         xmax = (probs[i, xs]).max()
    #         ymax = (probs[i, ys]).max()
    #         if xmax <= 0.5 or ymax <= 0.5:
    #             continue
    #         if xmax > ymax:
    #             probs[i, ys] = 1-xmax
    #         elif ymax > xmax:
    #             probs[i, xs] = 1-ymax

    pf.iloc[:, 1:] = probs
    prob_post_file = prob_file.replace('.xlsx', '_post.xlsx')
    pf.to_excel(prob_post_file, index=False)
    return prob_post_file


def evaluate(lf, prob_file, post=False, tree=None, add_other=True):
    # TODO:gt抽取非其他疾病的数据
    if post:
        assert tree is not None
        prob_file = postprocess(prob_file, tree)
    pf = pd.read_excel(prob_file)
    probs = pf.iloc[:, 1:].values
    labels = lf.iloc[:, 1:-1].values.astype(int)
    assert probs.shape == labels.shape
    if add_other:
        pathologies = lf.columns[1:-1].to_list()+['其他疾病']
        case_num, class_num = labels.shape

        others = 1-probs.max(1)
        probs = np.insert(probs, class_num, others, axis=1)
        others = (labels.sum(1) > 0).astype(int)
        labels = np.insert(labels, class_num, others, axis=1)
    else:
        pathologies = lf.columns[1:-1].to_list()
        pos_ind=labels.sum(1)>0
        labels=labels[pos_ind,:]
        probs=probs[pos_ind,:]

    AUCs, threshs = cal_auc(probs, labels)

    preds = (probs > threshs).astype(int)

    f1_scores, acc_scores = cal_f1_acc(preds, labels)

    df = pd.DataFrame({'AUC': AUCs, 'thresh': threshs,
                      'F1': f1_scores, 'ACC': acc_scores}).T
    df.columns = pathologies
    save_name='eval_other' if add_other else 'eval'
    df.to_excel(prob_file.replace('probs', save_name))

    return


def init_model(args, device):
    # Initialize BERT tokenizer and text encoder
    if args.use_flagemb:
        tokenizer = AutoTokenizer.from_pretrained(
            FLAG_PATH, do_lower_case=True)
        text_encoder = AutoModel.from_pretrained(FLAG_PATH)
    else:
        tokenizer = BertTokenizer.from_pretrained(LM_PATH, do_lower_case=True)
        text_encoder = BertModel.from_pretrained(LM_PATH)
    text_encoder.resize_token_embeddings(len(tokenizer))

    # Initialize image encoder and clip model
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
        channels=5)

    if args.use_flagemb:
        clip = CTSigLIP(
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
            dim_image=196608,    # 6*8*8*512 (48/3, 256/32)
            # dim_text=768,
            dim_text=1024,  # chinese bert and flag embed
            dim_latent=512,
            # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
            extra_latent_projection=False,
            use_mlm=False,
            downsample_image_embeds=False,
            use_all_token_embeds=False,
            text_latent_bias=args.use_bias)
    else:
        clip = CTCLIP(
            image_encoder=image_encoder,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
            # dim_image=196608,    # 6*8*8*512 (48/3, 256/32)
            dim_image=262144,    # 8*8*8*512 (48/6, 256/32)
            # dim_text=768,
            dim_text=1024,  # chinese bert
            dim_latent=512,
            # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
            extra_latent_projection=False,
            use_mlm=False,
            downsample_image_embeds=False,
            use_all_token_embeds=False)

    clip.to(device)
    # Load pretrained weights
    if hasattr(args, 'pretrained'):
        print('Load CLIP Pretrained')
        clip.load(args.pretrained)

        # Initialize Classifier
        classifier = TextGuideImageClassifier(
            clip.dim_latent, tokenizer, device, num_heads=8)
        if hasattr(args, 'cls_pretrained'):
            print('Load Classifier Pretrained')
            classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))

    elif hasattr(args, 'cls_pretrained'):
        print('Load Classifier Pretrained')
        classifier = ImageClassifier(image_encoder,
                                     # 6*8*8*512 (48/3, 256/32)
                                     dim_image=196608,
                                     dim_latent=512,
                                     device=device, num_heads=8)
        classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))

    clip.eval()
    classifier.eval()
    classifier.to(device)

    return tokenizer, clip, classifier


def inference(args):
    print('Inference')
    device = torch.device('cuda', args.gpu_id)
    tokenizer, model, classifier = init_model(args, device)

    valid_ds = MultiMR_ReportDataset_Infer(
        data_folder=args.data_valid, data_list_file=args.reports_file_valid, label_file=args.labels_file_valid, modal_channels=5)
    valid_dl = DataLoader(valid_ds, num_workers=8, batch_size=1, shuffle=False)

    model.to(device)

    text_tokens = tokenizer(
        pathologies_all, return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(
        device)

    os.makedirs(args.save, exist_ok=True)
    if hasattr(args, 'pretrained'):
        if hasattr(args, 'cls_pretrained'):
            lf = pd.read_excel(args.labels_file_valid)
            validating(model, classifier, text_tokens,
                       valid_ds.level_diseases, valid_dl, device, args.save)
            evaluate(lf, join(args.save, 'probs.xlsx'))
            evaluate(lf, join(args.save, 'probs.xlsx'), True, tree)
        else:
            # zero_shot(model, tokenizer, valid_ds.level_diseases,
            #           args.zero_shot_diseases, valid_dl, device, args.save)
            lf = pd.read_excel(join(args.save, 'zero_shot_targets.xlsx'))
            # evaluate(lf, join(args.save, 'zero_shot_probs.xlsx'))
            # evaluate(lf, join(args.save, 'zero_shot_probs.xlsx'), True, tree)
            evaluate(lf, join(args.save, 'zero_shot_probs.xlsx'),
                    False, tree, add_other=False)
            evaluate(lf, join(args.save, 'zero_shot_probs.xlsx'), True, tree, False)

    elif hasattr(args, 'cls_pretrained'):
        image_classify(classifier, valid_ds.level_diseases,
                       valid_dl, device, args.save)
        lf = pd.read_excel(args.labels_file_valid)
        evaluate(lf, join(args.save, 'probs.xlsx'))
        evaluate(lf, join(args.save, 'probs.xlsx'), True, tree)


class Inference_Args:
    zero_shot_diseases = []
    train = 'val'
    use_flagemb = False
    use_bias = False
    pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese4/CTClip.best_c5_pair_mix.pt"
    # pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese_finetune/clip_ft_best.pt"
    # cls_pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese_finetune/classifier_best.pt"
    # pretrained = "/data/yichu/projects/mr_lm/results/siglip_flagchs_heir2_randimpr_abnorm/CTClip.best.pt"
    # pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_flagchs_finetune/clip_ft_best.pt"
    # cls_pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_flagchs_finetune/classifier_best.pt"
    # cls_pretrained = "/data/xintong/Data/MR_BRAIN_LM/results/image_classifier/vit_classifier_best.pt"
    save_dir_name = 'ctclip_chinese4'
    gpu_id = 3
    if train == 'val':
        # reports_file_valid = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val_hierclass2.xlsx"
        # labels_file_valid = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val_hierclass2_labels.xlsx"
        reports_file_valid = "/data/xintong/Projects/LargeModel/train_val_dataset/test_label/val_hierclass2.xlsx"
        labels_file_valid = "/data/xintong/Projects/LargeModel/train_val_dataset/test_label/val_hierclass2_labels.xlsx"
    else:
        reports_file_valid = "/data/xintong/Projects/LargeModel/train_val_dataset/train_hierclass2.xlsx"
        labels_file_valid = "/data/xintong/Projects/LargeModel/train_val_dataset/train_hierclass2_labels.xlsx"
    data_valid = "/data/xintong/maui/MR_BRAIN_LM/project/data/"
    save = os.path.join("/data/xintong/Data/MR_BRAIN_LM/results/test/",
                        save_dir_name, train)


def select_train_fro_test():
    reports_file_train = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/train_hierclass.xlsx"
    labels_file_train = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/train_hierclass_labels.xlsx"
    labels_file_valid = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val_hierclass_labels.xlsx"

    lf = pd.read_excel(labels_file_valid)
    diseases = list(tree.path_name_label.keys())+['其他疾病']

    disease_index_dict = defaultdict(set)

    for i, ll in lf.iterrows():
        for d in diseases:
            if d in ll[-1]:
                disease_index_dict[d].add(i)
    diseases_num_dict = {label: len(
        disease_index_dict[label]) for label in disease_index_dict}

    lf = pd.read_excel(labels_file_train)
    cases = set()
    for d, num in diseases_num_dict.items():
        if d == '其他疾病':
            d_pos = lf[lf.iloc[:, 1:-1].values.sum(1) == 0].case.to_list()
        else:
            d_pos = lf[lf[d] > 0].case.to_list()
        cases.update(random.sample(d_pos, k=min(num, len(d_pos))))

    lf = lf[lf.case.isin(cases)]
    lf.to_excel(
        "/data/xintong/Data/MR_BRAIN_LM/results/test/less_train_hierclass_labels.xlsx", index=False)

    rf = pd.read_excel(reports_file_train)
    rf = rf[rf.case.isin(cases)]
    rf.to_excel(
        "/data/xintong/Data/MR_BRAIN_LM/results/test/less_train_hierclass.xlsx", index=False)


if __name__ == '__main__':
    # select_train_fro_test()
    args = Inference_Args()
    inference(args)
