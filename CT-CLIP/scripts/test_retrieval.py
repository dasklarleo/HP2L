import os
from os.path import join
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
from ct_clip.multilabel_tree_cls import brain_disease_dict, MR_Brain_Disease_Tree, TextGuideImageClassifier, ImageClassifier, TextGuideImageClassifier_Separable
import numpy as np
from pathlib import Path
import pandas as pd
import shutil
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal
import random
from models.image_encoder import MRConvNeXt

# os.environ["CUDA_VISIBLE_DEVICES"] = "2"

LM_PATH = "/Project/MR_BRAIN_LM/project/pretrained_weight/chinese_rbtl3_pytorch/"
FLAG_PATH = "/project/MR_BRAIN_LM/project/pretrained_weight/FlagEmbedding/pretrained/bge-large-zh-v1.5/"
tree = MR_Brain_Disease_Tree(brain_disease_dict)
level0 = list(brain_disease_dict.keys())
tree.assign_mutually_exclusive(level0[:-1], level0[-1:])
# pathologies_all = [n for n, _ in tree.path_name_label.values()]
pathologies_all = list(tree.disease_labels.keys())


def get_lr(optimizer):
    # Function to get the current learning rate of the optimizer
    for param_group in optimizer.param_groups:
        return param_group['lr']


logs = {}

def smooth_gt_label(pred, gt):
    # TODO:模型确定后，需要更新gt，然后应用
    pred_pos=pred>0.5
    fp=pred_pos & (gt==0)
    fn=(~pred_pos) & (gt==1)
    
    # 标签只有大类脑梗塞，未明确小类，预测到小类也是正确的
    l0_ind=tree.disease_labels['脑梗塞']
    # level_labels[{一级类别:{二级类别}}, {二级类别:{三级类别}}]
    l1_inds=list(tree.level_labels[1][l0_ind])
    if gt[l0_ind] and gt[l1_inds].sum()==0 and pred_pos[l1_inds].any():
        pred_inds=[l for l in l1_inds if pred_pos[l]]
        gt[pred_inds]=1
    
    # 慢性陈旧性梗塞预测为陈旧软化灶，是可接受的，反之不可，(范围: 慢性陈旧性梗塞<陈旧软化灶)
    ind_chr, ind_soft=tree.disease_labels['慢性陈旧性梗塞'], tree.disease_labels['陈旧软化灶']
    if fp[ind_chr] and pred_pos[ind_soft] and gt[ind_soft]:
        gt[ind_chr]=1
    if fn[ind_chr] and pred_pos[ind_soft] and gt[ind_soft]:
        gt[ind_chr]=0
        
    # 非急性腔梗预测为慢性陈旧性梗塞、陈旧软化灶，是可接受的
    ind_la=tree.disease_labels['腔隙性梗塞']
    if gt[ind_chr]==0 and gt[ind_la]:
        if fp[ind_soft]:
            gt[ind_soft]=1
        if fp[ind_chr]:
            gt[ind_chr]=1
        if fn[ind_la] and (pred_pos[ind_chr] or pred_pos[ind_soft]):
            gt[ind_la]=0
    
    # 仅有轻微脑白质高信号也可以认为是未见异常
    ind_wmh, ind_norm=tree.disease_labels['脑白质高信号'], tree.disease_labels['未见异常']
    if gt[ind_wmh+1:ind_norm].sum()==0:
        if fp[ind_wmh] and fn[ind_norm]:
            gt[ind_wmh]=1
            gt[ind_norm]=0
        if fn[ind_wmh] and fp[ind_norm]:
            gt[ind_wmh]=0
            gt[ind_norm]=1
    
    return gt


def cos_sim_topk(vector, tensor, k=1000):
    norm_v = torch.norm(vector,p=2,dim=1)
    norm_t = torch.norm(tensor, p=2, dim=1)
    sim_list = tensor @ vector.squeeze()
    sim_list/=norm_v*norm_t
    values, inds = torch.topk(sim_list, k)
    # print('Max Cosine Similarity:',values[0])
    return inds


def retrieval_process(image_latent, text_latents, labels, k):
    class_total = labels.sum(0)
    topk_inds = cos_sim_topk(image_latent, text_latents, k)
    topk_label = labels[topk_inds]
    probs0 = topk_label.sum(0)/class_total
    probs=topk_label.sum(0)/len(topk_label)
    # print('Retrieval Probs:',probs0,probs)
    return probs, topk_inds


def save_latents(model, tokenizer, dl, device, save_path, mode='image'):
    print("=== Save Text Latents of Training Set===")
    with torch.no_grad():

        model.eval()
    
        latents_arr=[]
        for batch in tqdm.tqdm(dl,total=len(dl)):
            torch.cuda.empty_cache()

            valid_data, text, onehotlabels, add_text = batch
            # if not onehotlabels.any():
            #     continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module

            # clip + text&image classifier
            text_tokens = tokenizer(list(text), return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            
            # image classifier
            # image_latents=model(valid_data,return_latents=True)
            
            if mode=='image':
                text_latents=image_latents
            
            if len(latents_arr)>0:
                latents_arr=torch.cat((latents_arr, text_latents.cpu()),dim=0)
            else:
                latents_arr=text_latents.cpu()
        
        print(latents_arr.shape)
        latents_arr=latents_arr.numpy()
        np.savez(save_path, data=latents_arr)
        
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
    if args.image_encoder=='vit':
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
        dim_image=262144
    else:
        image_encoder=MRConvNeXt(
            num_diagnoses = 10,
            num_modalities = args.modal_channels,
            num_blocks=[2,2,4,2],
            hidden_dims=[64,128,256,512], # [96,192,384,768]
            image_dim='3d',  # 3d/2d
            do_res=True,
            grn = False,
            drop_rate = 0.1,
            diagnose_dim = 512
        )
        dim_image=10*512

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
        if args.modal_channels==5:
            clip = CTCLIP(
                image_encoder=image_encoder,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
                # dim_image=196608,    # 6*8*8*512 (48/8, 256/32)
                dim_image=dim_image,    # 8*8*8*512 (48/6, 256/32)
                # dim_text=768,
                dim_text=1024,  # chinese bert
                dim_latent=512,
                # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
                extra_latent_projection=False,
                use_mlm=False,
                downsample_image_embeds=False,
                use_all_token_embeds=False)
        else:
            clip = CTCLIP(
            image_encoder=image_encoder,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
            dim_image=dim_image,    # 8*16*16*512 (48/4, 512/32)
            # dim_image=262144,    # 8*8*8*512 (48/6, 256/32)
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

    # Initialize Classifier
    classifier = TextGuideImageClassifier(clip.dim_latent, device, num_heads=8)
    # classifier=TextGuideImageClassifier_Separable(tree, clip.dim_latent, device)
    # classifier=LatentClassifier(clip.dim_latent, device)
    if hasattr(args, 'cls_pretrained'):
        print('Load Classifier Pretrained')
        classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))
    classifier.to(device)

    return tokenizer, text_encoder, clip, classifier

def init_classifier(args, device):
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

    return tokenizer, text_encoder, classifier, classifier


def get_text_features(input_text, tokenizer, text_encoder, device):
    text_tokens = tokenizer(
        input_text, return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(
        device)
    text_features = text_encoder(
        input_ids=text_tokens['input_ids'], attention_mask=text_tokens['attention_mask'])  # (**encoded_inputs)
    text_features = text_features.last_hidden_state[:, 0, :].to(device)
    return text_features

'''方法1，自定义函数 参考自 https://blog.csdn.net/qq_33757398/article/details/109210240'''
def model_structure(model):
    blank = ' '
    print('-' * 90)
    print('|' + ' ' * 11 + 'weight name' + ' ' * 10 + '|' \
          + ' ' * 15 + 'weight shape' + ' ' * 15 + '|' \
          + ' ' * 3 + 'number' + ' ' * 3 + '|')
    print('-' * 90)
    num_para = 0
    type_size = 1  # 如果是浮点数就是4

    for index, (key, w_variable) in enumerate(model.named_parameters()):
        if len(key) <= 30:
            key = key + (30 - len(key)) * blank
        shape = str(w_variable.shape)
        if len(shape) <= 40:
            shape = shape + (40 - len(shape)) * blank
        each_para = 1
        for k in w_variable.shape:
            each_para *= k
        num_para += each_para
        str_num = str(each_para)
        if len(str_num) <= 10:
            str_num = str_num + (10 - len(str_num)) * blank

        print('| {} | {} | {} |'.format(key, shape, str_num))
    print('-' * 90)
    print('The total number of parameters: ' + str(num_para))
    print('The parameters of Model {}: {:4f}M'.format(model._get_name(), num_para * type_size / 1000 / 1000))
    print('-' * 90)

def f_beta_score(group_file, prob_file, threshs, save_file):
    df = pd.read_excel(group_file)
    diseases = df.columns[1:-1].to_list()
    pf = pd.read_excel(prob_file)
    probs = pf[diseases].values
    num_d = len(diseases)
    pred_list = (probs > threshs).astype(int)
    tp = np.zeros(num_d)
    fp = np.zeros(num_d)
    fn = np.zeros(num_d)
    tn = np.zeros(num_d)
    count = 0
    for c in df.case.unique():
        labels = df[df.case == c].iloc[:, 1:-1].values
        preds = pred_list[count]
        group_mask = labels > 0
        soft_label = labels.max(0)
        for mask_i in group_mask:
            # mask_i:当前组包含的类别位置，label=0.5只计算tp
            # 组内任一类别预测阳性即正确，无论label=1/0.5
            tp += (preds & mask_i)
            # 没有预测到组内的任何类别，明确类别label=1是假阴
            # if preds[mask_i].sum() == 0:
            fn += (~preds & (soft_label == 1))
        # 排除类别label=0是假阳
        fp += (preds & (soft_label == 0))
        tn += (~preds & (soft_label < 1))
        count += 1
    precision = (tp/(tp+fp)).round(2)
    recall = (tp/(tp+fn)).round(2)
    f1 = (tp/(tp+0.5*fp+0.5*fn)).round(2)
    f2 = (tp/(tp+0.2*fp+0.8*fn)).round(2)
    spec = (tn/(tn+fp)).round(2)
    print('Precision:', dict(zip(diseases, precision)))
    print('Recall:', dict(zip(diseases, recall)))
    print('Specificity:', dict(zip(diseases, spec)))
    print('F1 Score:', dict(zip(diseases, f1)))
    print('F2 Score:', dict(zip(diseases, f2)))
    df = pd.DataFrame(np.stack((precision, recall, spec, f1, f2)), columns=diseases)
    df.index = ['Precision', 'Recall', 'Specificity', 'F1 Score', 'F2 Score']
    df.to_excel(save_file)

def test(args):
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, model, classifier = init_model(args, device)
    # tokenizer, text_encoder, model, classifier = init_classifier(args, device)
    
    valid_ds = MultiMR_ReportDataset_Infer(
        data_folder=args.data_valid, data_list_file=args.reports_file_valid, label_file=args.labels_file_valid, 
        target_shape=args.target_shape, target_spacing=args.target_spacing,
        modal_channels=args.modal_channels, use_mask=args.use_mask)
    valid_dl = DataLoader(valid_ds, num_workers=8, batch_size=1, shuffle=False)

    model.to(device)
    
    # model_structure(model)
    # model_structure(classifier)
    # return

    # devices = list(range(torch.cuda.device_count()))
    # print('Using devices', devices)
    # model = torch.nn.DataParallel(model, device_ids=devices)

    # disease_features=get_text_features(pathologies_all, tokenizer, text_encoder, device)
    
    # text_feat_sum=[text_features[i].sum() for i in range(32)]

    # classifier = torch.nn.DataParallel(classifier, device_ids=devices)
    plotdir=args.save
    Path(plotdir).mkdir(parents=True, exist_ok=True)
    Path(args.text_latents_file).parent.mkdir(parents=True, exist_ok=True)
    
    if args.retrieval:
        if (not os.path.exists(args.text_latents_file)) or args.overwrite_latents_file:
            ds = MultiMR_ReportDataset(data_folder=args.data_train, data_list_file=args.reports_file_train, label_file=args.labels_file_train, 
                                target_shape=args.target_shape, target_spacing=args.target_spacing, modal_channels=args.modal_channels, use_mask=args.use_mask)
            dl = DataLoader(ds, num_workers=1, batch_size=args.batch_size, shuffle=False)
            save_latents(model, tokenizer, dl, device, args.text_latents_file, args.mode)
        text_latents_arr=np.load(args.text_latents_file)['data']
        lf = pd.read_excel(args.labels_file_train)
        labels_arr = (lf.iloc[:,1:-1].values==1).astype(float)
        
        text_latents_arr=torch.FloatTensor(text_latents_arr).to(device)
        labels_arr=torch.FloatTensor(labels_arr).to(device)
        print(text_latents_arr.shape,labels_arr.shape)
        
    print("=== Testing ===")
    with torch.no_grad():
        pathologies = valid_ds.level_diseases+['其他疾病']

        # logs['f1_scores'] = np.zeros(len(pathologies))
        # logs['acc_scores'] = np.zeros(len(pathologies))

        model.eval()
        classifier.eval()
        predictedall = []
        realall = []
        proball = []
        all_topk_inds=[]

        val_cases = []
        
        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):
            # if i>100:
            #     break
            torch.cuda.empty_cache()

            valid_data, add_text, onehotlabels, name_acc = batch
            # if not onehotlabels.any():
            #     continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module
                classifier = classifier.module

            # sigmoid
            # text = [p+'。'+Disease_Book[p] for p in pathologies]
            
            # clip + text&image classifier
            # print(add_text)
            
            text_tokens = tokenizer(pathologies_all+[add_text[0]], return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            # text_latents = text_latents.unsqueeze(1)
            
            # image classifier
            # image_latents=model(valid_data,return_latents=True)
            
            if args.retrieval:
                probs, topk_inds=retrieval_process(image_latents, text_latents_arr, labels_arr, args.topk)
                # print(probs,'\n',onehotlabels[0])
                predictedlabels = probs.detach().cpu().numpy()
                all_topk_inds.append(topk_inds.cpu().numpy())
            else:
                probs = classifier(image_latents, text_latents)
                predictedlabels = probs.detach().cpu().numpy()[0]
            # text_latents = text_latents.unsqueeze(0)
            # print('Validation text latents:',text_latents.shape, image_embeds.shape)
            # probs = classifier(image_embeds, text_latents, add_channel=1)

            # print('Validation Output:', output.shape)
            
            onehotlabels = onehotlabels.detach().cpu().numpy()[0]
            onehotlabels[onehotlabels==0.5]=0
            # onehotlabels=smooth_gt_label(predictedlabels, onehotlabels)
            
            # print('Pred Prob: ', predictedlabels)
            other = 1-predictedlabels.max()
            predictedlabels = np.append(predictedlabels, other)
            predictedall.append(predictedlabels)
            proball.append([name_acc[0]]+predictedlabels.tolist())
            
            other = 0 if onehotlabels.any() else 1
            onehotlabels = np.append(onehotlabels, other)
            realall.append(onehotlabels)
            # val_cases.append(name_acc[0])
            # Print and save classification report

        np.savez(args.topk_index_file, data=np.array(all_topk_inds))
        
        dfs = pd.DataFrame(proball, columns=['case']+pathologies)
        dfs.to_excel(f'{plotdir}/{args.testset}_probs.xlsx', index=False)
        proball = []

        realall = np.array(realall)
        predictedall = np.array(predictedall)

        dfs = evaluate_internal(
            predictedall, realall, pathologies, plotdir)

        realall = np.rint(realall).astype(int)
        predictedall = np.rint(predictedall).astype(int)

        auc = np.round(dfs.iloc[0].to_numpy(), 4)
        auc_log = dict(zip(pathologies, auc))
        # mean_auc = np.mean(np.concatenate((auc[:11],auc[12:20],auc[21:-1])))
        # mean_auc = np.mean(np.concatenate((auc[:19],auc[20:-1])))
        print('AUC:', auc_log)
        threshs = np.round(dfs.iloc[1].to_numpy(), 6)
        threshs_log = dict(zip(pathologies, threshs))
        print('Threshold:', threshs_log)
        
        # writer = pd.ExcelWriter(f'{plotdir}/ROC_AUC_K{args.topk}_{args.testset}_{args.tag}.xlsx', engine='xlsxwriter')
        dfs.iloc[0] = auc * 100
        dfs.to_excel(f'{plotdir}/ROC_AUC_K{args.topk}_{args.testset}_{args.tag}.xlsx', index=False)
        # dfs.to_excel(writer, sheet_name='Sheet1', index=False)
        # writer.close()
        
        f_beta_score(args.labels_file_valid, f'{plotdir}/probs.xlsx', threshs[:-1], f'{plotdir}/eval_score_{args.testset}.xlsx')


def save_latents_only(args):
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, model, classifier = init_model(args, device)
    # tokenizer, text_encoder, model, classifier = init_classifier(args, device)
    
    model.to(device)
    
    Path(args.save).mkdir(parents=True, exist_ok=True)
    
    for dataset in ['valid','test']:
        save_file=join(args.save,f'{dataset}set_latents.npz')
        report_file=f'reports_file_{dataset}'
        label_file=f'labels_file_{dataset}'
        if (not os.path.exists(save_file)) or args.overwrite_latents_file:
            ds = MultiMR_ReportDataset(data_folder=args.data_root, data_list_file=args.__getitem__(report_file),
                                label_file=args.__getitem__(label_file), modal_channels=args.modal_channels, use_mask=args.use_mask)
            dl = DataLoader(ds, num_workers=8, batch_size=args.batch_size, shuffle=False)
            save_latents(model, tokenizer, dl, device, save_file, args.mode)
        
    
class E2E_Args:
    use_flagemb = False
    use_bias = False
    supervision_clip = True
    modal_channels=4
    use_mask=False
    image_encoder='vit'
    # image_encoder='cnn'
    
    retrieval=True
    overwrite_latents_file=False
    mode='image'
    topk=2000
    testset='val3'
    batch_size=16
    tag='best'
    save_name=f'predict/{tag}'
    
    folder_name='retrieval_test'
    latent_dir=f'latents' 
    group_prefix='total_'
    
    gpu_id = 0
    
    data_train = "/Project/MR_BRAIN_LM/project/data"
    data_valid = "/Project/MR_BRAIN_LM/project/data"
    
    reports_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/train3.xlsx"
    reports_file_valid = f"/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/{testset}.xlsx"
    labels_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/train3_labels.xlsx"
    labels_file_valid = f"/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/{testset}_labels.xlsx"
    
    
    text_latents_file=f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/{latent_dir}/trainset_{mode}_latents_{tag}.npz"
    topk_index_file=f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/{save_name}/{testset}_topk_index.npz"
    save = f"/fulltime/MR_BRAIN_LM/results/results/{folder_name}/{save_name}/"


class Latent_Args:
    use_flagemb = False
    use_bias = False
    supervision_clip = True
    modal_channels=5
    use_mask=False
    
    retrieval=True
    overwrite_latents_file=False
    mode='text'
    topk=2000
    batch_size=16
    step=6000
    
    folder_name='ctclip_add_text_round12'
    
    pretrained = f"/xintong.wu/Projects/BrainLM/results/{folder_name}/clip_ft_best.pt"
    # cls_pretrained = f"/xintong.wu/Projects/BrainLM/results/{folder_name}/classifier_best.pt"
    
    gpu_id = 0
    
    data_root = "/Project/MR_BRAIN_LM/project/data"
    
    reports_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12.xlsx"
    labels_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12_labels.xlsx"
    
    reports_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12.xlsx"
    labels_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12_labels.xlsx"
    
    reports_file_test = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/internal_test.xlsx"
    labels_file_test = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/internal_test_labels.xlsx"
    
    save = f"/fulltime/MR_BRAIN_LM/results/{folder_name}/{mode}_latents"
    
    def __getitem__(self,item):
        return getattr(self,item)


if __name__ == '__main__':
    
    args = E2E_Args()
    if args.image_encoder=='vit':
        args.modal_channels=5
        args.target_shape=[48, 256, 256]
        args.target_spacing=[3., 1., 1.]
        args.pretrained = f"/fulltime/MR_BRAIN_LM/results/results/ctclip_add_text_soft/clip_large_best.pt"
    elif args.image_encoder=='cnn':
        args.modal_channels=5
        args.target_shape=[32, 512, 512]
        args.target_spacing=[5., 0.5, 0.5]
        args.pretrained = f"/fulltime/MR_BRAIN_LM/results/results/ctclip_soft_filter_cnn_cliponly/clip_total_latest.pt"
    test(args)
    
