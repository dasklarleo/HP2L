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
from ct_clip.multilabel_tree_cls import brain_disease_dict, MR_Brain_Disease_Tree, TextGuideImageClassifier, LatentClassifier, TextGuideImageClassifier_Separable
import numpy as np
from pathlib import Path
import pandas as pd
import shutil
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal
import random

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
    pred_pos=pred>0.5
    fp=pred_pos & (gt==0)
    fn=(~pred_pos) & (gt==1)
    
    # 标签只有大类脑梗塞，未明确小类，预测到小类也是正确的
    l0_ind=2
    l1_inds=[3, 4, 5]
    if gt[l0_ind] and gt[l1_inds].sum()==0 and pred_pos[l1_inds].any():
        pred_inds=[l for l in l1_inds if pred_pos[l]]
        gt[pred_inds]=1
    
    # 慢性陈旧性梗塞预测为陈旧软化灶，是可接受的
    ind1,ind2=4, 10
    if fp[ind1] and pred_pos[ind2] and gt[ind2]:
        gt[ind1]=1
    if fn[ind1] and pred_pos[ind2] and gt[ind2]:
        gt[ind1]=0
        
    # 非急性腔梗预测为慢性陈旧性梗塞、陈旧软化灶，是可接受的
    if gt[4]==0 and gt[5]:
        if fp[10]:
            gt[10]=1
        if fp[5]:
            gt[5]=1
    
    # 仅有轻微脑白质高信号也可以认为是未见异常
    ind1,ind2=1, 22
    if gt[ind1+1:ind2].sum()==0:
        if fp[ind1] and fn[ind2]:
            gt[ind1]=1
            gt[ind2]=0
        if fn[ind1] and fp[ind2]:
            gt[ind1]=0
            gt[ind2]=1
    
    return gt


def cos_sim_topk(vector, tensor, k=1000):
    norm_v = torch.norm(vector,p=2,dim=1)
    norm_t = torch.norm(tensor, p=2, dim=1)
    sim_list = tensor @ vector.squeeze()
    sim_list/=norm_v*norm_t
    values, inds = torch.topk(sim_list, k)
    print('Max Cosine Similarity:',values[0])
    return inds


def retrieval_process(image_latent, text_latents, labels):
    # class_total = labels.sum(0)
    topk_inds = cos_sim_topk(image_latent, text_latents)
    topk_label = labels[topk_inds]
    # probs0 = topk_label.sum(0)/class_total
    probs=topk_label.sum(0)/len(topk_label)
    print('Retrieval Probs:', probs)
    return probs


def save_latents(model, tokenizer, dl, device, save_root, mode='text'):
    print(f"=== Save {mode} Latents of Training Set ===")
    # if not os.path.exists(text_latents_file):
    with torch.no_grad():

        model.eval()
    
        latents_arr=[]
        for batch in tqdm.tqdm(dl,total=len(dl)):
            torch.cuda.empty_cache()

            valid_data, text, onehotlabels, add_text = batch
            if not onehotlabels.any():
                continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module

            text_tokens = tokenizer(list(text), return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            
            if mode=='image':
                text_latents=image_latents
            
            if len(latents_arr)>0:
                latents_arr=torch.cat((latents_arr,text_latents.cpu()),dim=0)
            else:
                latents_arr=text_latents.cpu()
        
        print(latents_arr.shape)
        latents_arr=latents_arr.numpy()
        latents_file_path=f'{save_root}/trainset_{mode}_latents.npz'
        np.savez(latents_file_path, data=latents_arr)
        
    print("=== Finish Saving Latents ===")
    return latents_file_path

def validating(model, tokenizer, valid_ds, valid_dl, device, args, best_auc):
    print("=== Start Validating ===")
    with torch.no_grad():
        pathologies = valid_ds.level_diseases+['其他疾病']

        # logs['f1_scores'] = np.zeros(len(pathologies))
        # logs['acc_scores'] = np.zeros(len(pathologies))

        plotdir = os.path.join(args.save, 'Validation')
        Path(plotdir).mkdir(parents=True, exist_ok=True)
        
        
        tmp_ds = MultiMR_ReportDataset(data_folder=args.data_train, data_list_file=args.reports_file_train,
                            label_file=args.labels_file_train, modal_channels=args.modal_channels, use_mask=args.use_mask)
        tmp_dl = DataLoader(tmp_ds, num_workers=8, batch_size=args.save_latent_batch_size, shuffle=False)
        
        text_latents_file=save_latents(model, tokenizer, tmp_dl, device, plotdir, args.retrieval_mode)
        
        text_latents_arr=np.load(text_latents_file)['data']
        text_latents_arr=torch.FloatTensor(text_latents_arr).to(device)
        
        lf = pd.read_excel(args.labels_file_train)
        labels_arr = lf.iloc[:,1:-1].values
        labels_arr=torch.FloatTensor(labels_arr).to(device)
        
        print(text_latents_arr.shape, labels_arr.shape)
        
        model.eval()
        predictedall = []
        realall = []
        proball = []
        val_cases = []
        for i, batch in enumerate(valid_dl):
            torch.cuda.empty_cache()

            valid_data, add_text, onehotlabels, name_acc = batch
            if not onehotlabels.any():
                continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module

            # sigmoid
            # text = [p+'。'+Disease_Book[p] for p in pathologies]
            
            # print(add_text)
            text_tokens = tokenizer(pathologies_all+[add_text[0]], return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            
            print(f"Val Step: {i}/{len(valid_dl)}")
            print('GT:',onehotlabels[0])
            probs=retrieval_process(image_latents, text_latents_arr, labels_arr)
            predictedlabels = probs.detach().cpu().numpy()
            
            onehotlabels = onehotlabels.detach().cpu().numpy()[0]
            # onehotlabels=smooth_gt_label(predictedlabels, onehotlabels)
            
            proball.append([name_acc[0]]+predictedlabels.tolist())
            # print('Pred Prob: ', predictedlabels)
            other = 1-predictedlabels.max()
            predictedlabels = np.append(predictedlabels, other)
            predictedall.append(predictedlabels)
            
            other = 0 if onehotlabels.any() else 1
            onehotlabels = np.append(onehotlabels, other)
            realall.append(onehotlabels)
            # val_cases.append(name_acc[0])
            # Print and save classification report

        dfs = pd.DataFrame(proball, columns=['case']+pathologies[:-1])
        dfs.to_excel(f'{plotdir}/probs.xlsx', index=False)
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
        if auc > best_auc:
            with open(f'{args.save}/log.txt', 'a+') as f:
                f.write(f'AUC Score: {auc_log}\n')
                f.write(f'Threshold: {threshs_log}\n')
            writer = pd.ExcelWriter(
                f'{plotdir}/ROC_AUC.xlsx', engine='xlsxwriter')
            dfs.iloc[0] = auc * 100
            dfs.iloc[1] = threshs
            dfs.to_excel(writer, sheet_name='Sheet1', index=False)
            writer.close()
        return auc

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
        clip.load(args.pretrained)
    # Freeze partitional model
    for name, param in clip.named_parameters():
        # if "temperature" in name:
        #     print(name, param.shape)
        if "latent" in name:
            print(name, param.shape)
        elif ('text_transformer' in name) and args.freeze_text_encoder:
            # print('Finetune Text Transformer', param.shape)
            param.requires_grad = False
        elif ('visual_transformer' in name) and args.freeze_image_encoder:
            # print('Finetune Visual Transformer:', param.shape)
            param.requires_grad = False
        else:
            param.requires_grad = True


    return tokenizer, text_encoder, clip


def get_text_features(input_text, tokenizer, text_encoder, device):
    text_tokens = tokenizer(
        input_text, return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(
        device)
    text_features = text_encoder(
        input_ids=text_tokens['input_ids'], attention_mask=text_tokens['attention_mask'])  # (**encoded_inputs)
    text_features = text_features.last_hidden_state[:, 0, :].to(device)
    return text_features



def train(args):
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, model = init_model(args, device)
    
    index_dict, neg_dict = disease_index(args.labels_file_train, tree)
    sampler = EpochConcateSampler_balance(args.epochs, index_dict, neg_dict)
    ds = MultiMR_ReportDataset(data_folder=args.data_train, data_list_file=args.reports_file_train,
                               label_file=args.labels_file_train, modal_channels=args.modal_channels, use_mask=args.use_mask)
    dl = DataLoader(ds, num_workers=8, batch_size=args.train_batch_size, sampler=sampler)
    
    valid_ds = MultiMR_ReportDataset_Infer(
        data_folder=args.data_valid, data_list_file=args.reports_file_valid, label_file=args.labels_file_valid, modal_channels=args.modal_channels, use_mask=args.use_mask)
    valid_dl = DataLoader(valid_ds, num_workers=8, batch_size=1, shuffle=False)

    model.to(device)

    # devices = list(range(torch.cuda.device_count()))
    # print('Using devices', devices)
    # model = torch.nn.DataParallel(model, device_ids=devices)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_steps, gamma=0.9, last_epoch=-1)
    
    os.makedirs(args.save, exist_ok=True)
    with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
        f.write(
            f'Save at: {os.path.basename(args.save)}, Batch size: {args.train_batch_size}, Initial LR: {args.lr}\n')
    
    best_auc = 0.75
    auc_mean = 0.0
    best_loss=float('inf')
    batch_loss=[]
    for step, batch in enumerate(dl):
        # torch.cuda.empty_cache()
        model.train()
        start_time = time.time()

        inputs, text, labels, add_text = batch
        # print('Class in Batch: ',add_text)
        # print(cls_str)
        inputs = inputs.to(device)
        labels = labels.to(device)
        cur_tokens = tokenizer(
            list(text), return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)

        loss, image_latents, text_latents = model(
            cur_tokens, inputs, device=device, return_latents=False, return_loss=True)
        
        loss_data = loss.item()

        optimizer.zero_grad()
        loss.backward(retain_graph=True)
        optimizer.step()
        scheduler.step()

        lr_i = get_lr(optimizer)
        batch_time = time.time() - start_time
        percent_complete = 100 * step / len(dl)
        print(
            f"Train Step: [{percent_complete:.0f}% {step}/{len(dl)}], Batch time {batch_time:.3f}, LR: {lr_i:.6f}, "
            f"Loss: {loss_data:.4f}", flush=True
        )
        with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
            f.write(f'Btach: {step}, Loss: {loss_data:.6f}\n')
    
        batch_loss.append(loss_data)
        if step % args.save_every_batch == 0:
            loss_mean=np.mean(batch_loss)
            batch_loss=[]
            # if step == 0:
            #     continue
            os.makedirs(args.save, exist_ok=True)

            # Access the underlying model to avoid the 'module.' prefix in state_dict keys
            model_to_save = model.module if hasattr(
                model, 'module') else model

            print('=== Saving model ===')
            print('Batch Loss: ',loss_mean)
            # Save the state_dict of the unwrapped model
            torch.save(model_to_save.state_dict(), os.path.join(
                args.save, f'clip_latest.pt'))

            # auc_mean = validating(model, tokenizer, valid_ds, valid_dl, device, args, best_auc)
            
            # Update Best model
            # if auc_mean > best_auc and step>100:
                # best_auc = auc_mean
            if loss_mean<best_loss:
                best_loss=loss_mean
                shutil.copyfile(os.path.join(args.save, f'clip_latest.pt'),
                                os.path.join(args.save, f'clip_best.pt'))


    
class E2E_Args:
    use_flagemb = False
    use_bias = False
    freeze_text_encoder = True
    freeze_image_encoder = False
    modal_channels=5
    use_mask=False
    
    retrieval_mode='image'
    # pretrained = "/xintong.wu/Projects/BrainLM/results/ctclip_chinese_add_text/clip_ft_best.pt"
    # pretrained = "/xintong.wu/Projects/BrainLM/results/ctclip_base_round12/clip_best.pt"
    
    gpu_id = 0
    lr = 1e-5
    wd = 1e-8
    
    epochs = 5000
    save_latent_batch_size=16
    train_batch_size = 4
    save_every_batch = 500
    lr_steps = 1500
    
    data_train = "/Project/MR_BRAIN_LM/project/data"
    data_valid = "/Project/MR_BRAIN_LM/project/data"
    
    reports_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12.xlsx"
    reports_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12.xlsx"
    labels_file_train = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/train_round12_labels.xlsx"
    labels_file_valid = "/Project/MR_BRAIN_LM/project/preprocess/round2_csvd/val_round12_labels.xlsx"
    
    # reports_file_train = "/xintong.wu/Projects/BrainLM/train_val_dataset/test_label/train_csvd2.xlsx"
    # reports_file_valid = "/xintong.wu/Projects/BrainLM/train_val_dataset/test_label/val_csvd2.xlsx"
    # labels_file_train = "/xintong.wu/Projects/BrainLM/train_val_dataset/test_label/train_csvd2_labels.xlsx"
    # labels_file_valid = "/xintong.wu/Projects/BrainLM/train_val_dataset/test_label/val_csvd2_labels.xlsx"
    
    save = "/xintong.wu/Projects/BrainLM/results/ctclip_base_round12/"

if __name__ == '__main__':
    
    args = E2E_Args()
    train(args)
    