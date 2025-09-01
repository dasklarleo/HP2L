import os
from os.path import join
import time
import torch
import torch.nn as nn
import tqdm
from transformer_maskgit import CTViT
from transformers import AutoTokenizer, AutoModel, BertTokenizer, BertModel
from ct_clip import CTCLIP, CTSigLIP
import torch.nn.functional as F
from src.args import parse_arguments
from src.models.utils import cosine_lr, torch_load, LabelSmoothing
from ct_clip.multilabel_tree_cls import brain_disease_dict, MR_Brain_Disease_Tree
import numpy as np
from pathlib import Path
import pandas as pd
import shutil
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal
import random
import nibabel as nib
from collections import defaultdict
from itertools import chain

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

LM_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/chinese_rbtl3_pytorch/"
FLAG_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/FlagEmbedding/pretrained/bge-large-zh-v1.5/"
tree = MR_Brain_Disease_Tree(brain_disease_dict)
level0 = list(brain_disease_dict.keys())
tree.assign_mutually_exclusive(level0[:-1], level0[-1:])
# pathologies_all = [n for n, _ in tree.path_name_label.values()]
pathologies_all = list(tree.disease_labels.keys())+['其他疾病']
disease_num = len(pathologies_all)
level_prefix = ['\n|_', '\n  |_', '\n    |_']


def cos_sim_topk(vector, tensor, k=1000):
    norm_v = torch.norm(vector, p=2, dim=1)
    norm_t = torch.norm(tensor, p=2, dim=1)
    sim_list = tensor @ vector.squeeze()
    sim_list /= norm_v*norm_t
    values, inds = torch.topk(sim_list, k)
    # print('Max Cosine Similarity:',values[0])
    return inds


def retrieval_process(image_latent, text_latents, labels, k):
    class_total = labels.sum(0)
    topk_inds = cos_sim_topk(image_latent, text_latents, k)
    topk_label = labels[topk_inds]
    probs0 = topk_label.sum(0)/class_total
    probs = topk_label.sum(0)/len(topk_label)
    # print('Retrieval Probs:',probs0,probs)
    return probs, topk_inds

# def find_similarity_report(reports, labels, topk_inds, pos_diseases):
#     labels=labels.detach().cpu().numpy()
#     topk_inds=topk_inds.detach().cpu().numpy()
#     label_k=labels[topk_inds]
#     report_k=reports[topk_inds]
#     dnum=len(label_k[0])
#     line=['']*dnum
#     # top1 of each disease
#     print(label_k.shape,report_k.shape)
#     for i in pos_diseases:
#         report_i=report_k[label_k[:,i]>0][0]
#         line[i]=report_i
#         print(i,'---',report_i)
#     # best combine of diseases
#     targ_pos=np.zeros((1,dnum))
#     targ_pos[:,list(pos_diseases)]=1
#     best_report=report_k[np.argsort(np.abs(label_k-targ_pos).sum(1))[0]]
#     print(best_report)
#     return line, best_report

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
        channels=args.modal_channels+int(args.use_mask))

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
            # dim_image=196608,    # 6*8*8*512 (48/8, 256/32)
            dim_image=262144,    # 8*8*8*512 (48/6, 256/32)
            # dim_text=768,
            dim_text=1024,  # chinese bert
            dim_latent=512,
            # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
            extra_latent_projection=False,
            use_mlm=False,
            downsample_image_embeds=False,
            use_all_token_embeds=False)

    # Load pretrained weights
    if hasattr(args, 'pretrained'):
        clip.load(Path(args.pretrained))
    # Freeze partitional model
    # for name, param in clip.named_parameters():
    #     # if "temperature" in name:
    #     #     print(name, param.shape)
    #     if "latent" in name:
    #         print(name, param.shape)
    #     elif ('text_transformer' in name) and args.freeze_text_encoder:
    #         # print('Finetune Text Transformer', param.shape)
    #         param.requires_grad = False
    #     elif ('visual_transformer' in name) and args.freeze_image_encoder:
    #         # print('Finetune Visual Transformer:', param.shape)
    #         param.requires_grad = False
    #     else:
    #         param.requires_grad = True

    
    return tokenizer, text_encoder, clip



def resample_tensor(tensor, current_spacing, target_spacing):

    # Calculate new dimensions
    original_shape = tensor.shape[2:]
    scaling_factors = [current_spacing[i] / target_spacing[i]
                       for i in range(len(original_shape))]
    new_shape = [int(original_shape[i] * scaling_factors[i])
                 for i in range(len(original_shape))]
    # Resize the tensor
    resized_tensor = F.interpolate(
        tensor, size=new_shape, mode='trilinear', align_corners=False)
    return resized_tensor


def read_and_preprocess(img_path, target_shape, target_spacing):
    nib_data = nib.load(img_path)
    img_data = nib_data.get_fdata()

    # Normalize [-1, 1]
    min_value, max_value = np.quantile(img_data, [0.001, 0.999])
    img_data = np.clip(img_data, min_value, max_value)
    if (max_value-min_value) == 0:
        print('0 Value:', img_path)
    img_data = (img_data-min_value)/(max_value-min_value+1e-9)*2-1

    tensor = torch.FloatTensor(img_data)
    tensor = tensor.unsqueeze(0).unsqueeze(0)
    # Resample
    old_spacing = nib_data.header.get_zooms()
    tensor = resample_tensor(tensor, old_spacing, target_spacing)

    tensor = tensor.squeeze()
    # Extract dimensions
    h, w, d = tensor.shape
    # Calculate cropping/padding values for height, width, and depth
    dh, dw, dd = target_shape
    h_start = max((h - dh) // 2, 0)
    h_end = min(h_start + dh, h)
    w_start = max((w - dw) // 2, 0)
    w_end = min(w_start + dw, w)
    d_start = max((d - dd) // 2, 0)
    d_end = min(d_start + dd, d)

    # Crop or pad the tensor
    tensor = tensor[h_start:h_end, w_start:w_end, d_start:d_end]

    pad_h_before = (dh - tensor.size(0)) // 2
    pad_h_after = dh - tensor.size(0) - pad_h_before

    pad_w_before = (dw - tensor.size(1)) // 2
    pad_w_after = dw - tensor.size(1) - pad_w_before

    pad_d_before = (dd - tensor.size(2)) // 2
    pad_d_after = dd - tensor.size(2) - pad_d_before

    tensor = F.pad(
        tensor, (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after), value=-1)

    return tensor


def prepare_single_data(case_dir, modalities, target_shape=[256, 256, 48], target_spacing=[1., 1., 3.]):
    images = []
    for m in modalities:
        file_name = m+'.nii.gz'
        img_path = os.path.join(case_dir, file_name)
        if not os.path.exists(img_path):
            # empty image filling 0 or -1
            img = torch.zeros(target_shape)
        else:
            try:
                img = read_and_preprocess(
                    img_path, target_shape, target_spacing)
            except Exception as e:
                print('Load Error: ', img_path, e)
                img = torch.zeros(target_shape)
        # img = img.permute(2, 0, 1)  # z, x, y
        img = img.permute(2, 1, 0)  # z, y, x
        img = img.unsqueeze(0)
        images.append(img)
    video_tensor = torch.cat(images, dim=0)
    return video_tensor.unsqueeze(0)

def probs2report(df):
    level_prefix = ['\n|_', '\n  |_', '\n    |_']

    kmin = 6
    kmax = 10
    dlist = df.columns[1:].to_list()
    probs = df.iloc[0, 1:].values
    threshs = df.iloc[1, 1:].values
    # 获得相对概率
    relative_probs = (probs-threshs)/threshs
    # 后处理层级类别和互斥类别
    if relative_probs[-2] > relative_probs[:-2].max():
        report = '颅脑MRI平扫未见明显异常。'
        if relative_probs[-1] > relative_probs[:-2].max():
            report = report+'\n'+'可能存在其他疾病，请结合其他临床检查。'
        return report
    relative_probs[-2] = 0
    # 排序
    sort_ind = np.argsort(relative_probs)[::-1]
    sort_ind = sort_ind[:min(int((relative_probs > 0.05).sum()), kmax)]
    kmin = min(kmin, len(sort_ind))
    # 生成报告：明确诊断和可能诊断
    main_diseases = defaultdict(list)
    report1 = "主要诊断："
    other_flag = False
    for i in sort_ind[:kmin]:
        if i == len(dlist)-1:
            other_flag = True
            continue
        path = np.array(tree.all_path_name_label[dlist[i]][1])
        if len(path) > 0:
            diff = path[~np.isin(path, main_diseases[path[0]])].tolist()
            main_diseases[path[0]] = main_diseases[path[0]]+diff
    main_diseases = list(chain.from_iterable(main_diseases.values()))
    for i in main_diseases:
        d = dlist[i]
        # if len(tree.all_path_name_label[dlist[i]][1]) == 1 or i == main_diseases[0]:
        #     report1 = report1+'\n'
        prefix = level_prefix[tree.disease_level_map[i]]
        d = prefix+d
        if d[-1] == '性':
            tail = '脑病' if d == '代谢中毒性' else '病变'
            d = d+tail
        report1 = report1+d
    report1 = report1+'\n\n'

    report2 = "次要诊断："
    # maybe_diseases = []
    maybe_diseases = defaultdict(list)
    if kmin < len(sort_ind):
        for i in sort_ind[kmin:]:
            if i == len(dlist)-1:
                other_flag = True
                continue
            path = np.array(tree.all_path_name_label[dlist[i]][1])
            if len(path) > 0:
                # diff = path[(~np.isin(path, maybe_diseases)) &
                #             (~np.isin(path, main_diseases))].tolist()
                # maybe_diseases = maybe_diseases+diff
                diff = path[(~np.isin(path, maybe_diseases[path[0]]))].tolist()
                maybe_diseases[path[0]] = maybe_diseases[path[0]]+diff
        maybe_diseases = list(chain.from_iterable(maybe_diseases.values()))
        for i in maybe_diseases:
            d = dlist[i]
            # if len(tree.all_path_name_label[dlist[i]][1]) == 1 or i == maybe_diseases[0]:
            #     report2 = report2+'\n'
            prefix = level_prefix[tree.disease_level_map[i]]
            d = prefix+d
            if d[-1] == '性':
                tail = '脑病' if d == '代谢中毒性' else '病变'
                d = d+tail
            report2 = report2+d
    report2 = report2+'\n\n'

    other = ''
    if other_flag:
        other = '可能存在其他疾病，请结合其他临床检查。'

    return report1+report2+other, set(main_diseases+maybe_diseases)

def sort_probs(probs, threshs):
    preds = np.zeros(disease_num)

    kmin = 20
    kmax = 30
    rp_min = 0.0

    # 获得相对概率
    relative_probs = (probs-threshs)/threshs
    # 后处理层级类别和互斥类别：正常颅脑
    if relative_probs[-2] > relative_probs[:-2].max():
        preds[-2] = 1
        if relative_probs[-1] > relative_probs[:-2].max():
            preds[-1] = 1
        return preds, None, kmin
    relative_probs[-2] = 0
    # 排序
    sort_ind = np.argsort(relative_probs)[::-1]
    sort_ind = sort_ind[:min(int((relative_probs > rp_min).sum()), kmax)]
    kmin = min(kmin, len(sort_ind))

    return preds, sort_ind, kmin


def generate_disease_table(preds, sort_ind, kmin):
    """
    生成层级表形式的类别预测文字
    preds: 平铺所有层级的类别预测结果[0,1,...]
    sort_ind: 用于生成的类别顺序
    kmin: 用于生成的类别数量
    """
    report = ''
    if preds[-2]:
        report = '颅脑MRI平扫未见明显异常。\n'

    # 生成层级类别报告
    if sort_ind is not None:
        main_diseases = defaultdict(list)
        for i in sort_ind[:kmin]:
            if i == disease_num-1:
                continue
            path = np.array(tree.all_path_name_label[pathologies_all[i]][1])
            if len(path) > 0:
                diff = path[~np.isin(path, main_diseases[path[0]])].tolist()
                main_diseases[path[0]] = main_diseases[path[0]]+diff
        main_diseases = list(chain.from_iterable(main_diseases.values()))
        for i in main_diseases:
            d = pathologies_all[i]
            prefix = level_prefix[tree.disease_level_map[i]]
            d = prefix+d
            if d[-1] == '性':
                tail = '脑病' if d == '代谢中毒性' else '病变'
                d = d+tail
            report = report+d
        report = report+'\n'
    else:
        main_diseases = []

    if preds[-1]:
        report += '可能存在其他疾病，请结合其他临床检查。'

    return report, set(main_diseases)

def find_similarity_report(reports, labels, topk_inds, pos_diseases):
    label_k = labels[topk_inds]
    report_k = reports[topk_inds]
    dnum = len(label_k[0])
    # best combine of diseases
    targ_pos = np.zeros((1, dnum))
    targ_pos[:, list(pos_diseases)] = 1
    chosen_ind = np.argsort(np.abs(label_k-targ_pos).sum(1))[0]
    best_report = report_k[chosen_ind]
    preds = label_k[chosen_ind]
    return preds, best_report

def test_single_case(args):
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, model = init_model(args, device)
    model.to(device)

    print("=== Loading Latents ===")
    text_latents_arr = np.load(args.text_latents_file)['data']
    lf = pd.read_excel(args.labels_file_train)
    labels_arr = (lf.iloc[:, 1:-1].values == 1).astype(float)

    text_latents_arr = torch.FloatTensor(text_latents_arr).to(device)
    labels_arr = torch.FloatTensor(labels_arr).to(device)
    print(text_latents_arr.shape, labels_arr.shape)
    
    reports_arr=pd.read_excel(args.report_file_train)[['findings','impression']].values
    
    case_list=os.listdir(args.data_root) if args.case is None else [args.case]
    for case in case_list:
        case_dir=join(args.data_root,case)
        plotdir = join(args.save,case)
        Path(plotdir).mkdir(parents=True, exist_ok=True)
        # if os.path.exists(f'{plotdir}/report.txt'):
        #     continue

        print("=== Testing ===")
        with torch.no_grad():
            model.eval()
            torch.cuda.empty_cache()

            input_tensor = prepare_single_data(case_dir, args.modalities)
            # if not onehotlabels.any():
            #     continue
            input_tensor = input_tensor.to(device)

            if "module" in model.__dict__:
                model = model.module

            text_tokens = tokenizer(['脑疾病一扫多查测试'], return_tensors="pt",
                                    padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(
                text_tokens, input_tensor,  device=device, return_latents=True)

            probs, topk_inds = retrieval_process(
                image_latents, text_latents_arr, labels_arr, args.topk)
            # print(probs,'\n',onehotlabels[0])
            probs = probs.detach().cpu().numpy()

            other = 1-probs.max()
            probs = np.append(probs, other)

            tf = pd.read_excel(args.val_auc_thresh_file)
            threshs = tf.iloc[1, :].values
            preds = (probs > threshs).astype(int)
            

            df = pd.DataFrame([probs, threshs, preds],
                            columns=pathologies_all)
            df.index = ['Probability', 'Threshold', 'Prediction']
            # df.to_excel(f'{plotdir}/disease_prediction.xlsx')
            
            df=pd.read_excel(f'{plotdir}/disease_prediction.xlsx')
            output_report, pos_diseases=probs2report(df)
            # with open(f'{plotdir}/report.txt','w') as f:
            #     f.write(output_report)
                
            # print(topk_inds,'\n',pos_diseases)
            # line, best_report=find_similarity_report(reports_arr, labels_arr, topk_inds, pos_diseases)
            # df = pd.DataFrame(line+[best_report], columns=['影像所见','诊断意见']).T
            # df.columns=pathologies_all+['组合报告']
            # df.to_excel(f'{plotdir}/retrieval_report.xlsx')
            
            lf = pd.read_excel(args.labels_file_train)
            train_labels = (lf.iloc[:, 1:-1].values).astype(float)
            other = (train_labels.sum(1) == 0).astype(float).reshape(-1, 1)
            train_labels = np.concatenate((train_labels, other), axis=1)
            topk_inds=topk_inds.detach().cpu().numpy()
            print('TopK Shape: ', topk_inds.shape,probs.shape,threshs.shape)
            p1, sort_ind, kmin = sort_probs(probs, threshs)
            report, pos_diseases = generate_disease_table(p1, sort_ind, kmin)
            with open(f'{plotdir}/report_all.txt','w') as f:
                f.write(report)

            p2, best_report = find_similarity_report(
                reports_arr, train_labels, topk_inds, pos_diseases)
            print(best_report)
            # 处理0.5的标签
            p2[(p2 > 0) & (p1 > 0)] = 1
            p2[p2 < 1] = 0
            # TODO:模板顺序：未见异常→占位→血管性
            sort_ind=np.where(p2)[0]
            kmin=int(sum(p2))
            report, pos_diseases = generate_disease_table(p2, sort_ind, kmin)
            with open(f'{plotdir}/report_fine.txt','w') as f:
                f.write(report)
            


class E2E_Args:
    use_flagemb = False
    use_bias = False
    supervision_clip = True
    modal_channels = 5
    use_mask = False

    mode = 'image'
    topk = 2000
    batch_size = 16
    tag = 'best2'
    folder_name = 'ctclip_add_text_soft'
    latent_dir = 'total_group'
    save_name = 'total_group'
    pretrained = f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/clip_total_best.pt"
    text_latents_file = f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/{latent_dir}/trainset_{mode}_latents.npz"
    labels_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/total/train_labels.xlsx"
    report_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/total/train.xlsx"
    val_auc_thresh_file = f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/{latent_dir}/ROC_AUC_K2000_val_{tag}.xlsx"

    gpu_id = 0
    modalities = ['T1', 'T2', 'FLAIR', 'DWI', 'ADC']
    
    data_root = "/fulltime/MR_BRAIN_LM/data/six_hospital/"
    save="/fulltime/MR_BRAIN_LM/data/six_hospital_all_result"
    case='a107064763'
    
    # data_root='/Project/MR_BRAIN_LM/project/data/'
    # save="/fulltime/MR_BRAIN_LM/data/val_output_report/"
    # case='batch185/bm_10394178'
    
    # text_latents_file = "/fulltime/MR_BRAIN_LM/results/results/ctclip_add_text_soft/predict/latents.h5"
    # "/data/xintong/maui/MR_BRAIN_LM/project_cache/results/results/ctclip_add_text_soft/predict/val1/trainset_labels"


if __name__ == '__main__':

    args = E2E_Args()
    test_single_case(args)
    args.case='a107463505'
    test_single_case(args)
