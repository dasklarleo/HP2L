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
import random
from sklearn.metrics import f1_score, accuracy_score
from eval import evaluate_internal
from test_retrieval import retrieval_process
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


def validating(model, classifier, tokenizer, valid_ds, valid_dl, device, results_folder, best_auc):
    print("=== Validating ===")
    with torch.no_grad():
        pathologies = valid_ds.level_diseases+['其他疾病']

        # logs['f1_scores'] = np.zeros(len(pathologies))
        # logs['acc_scores'] = np.zeros(len(pathologies))

        model.eval()
        classifier.eval()
        predictedall = []
        realall = []
        proball = []

        val_cases = []
        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):
            torch.cuda.empty_cache()

            valid_data, add_text, onehotlabels, name_acc = batch
            # if not onehotlabels.any():
            #     continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module
                classifier = classifier.module

            plotdir = str(results_folder / 'Validation')
            Path(plotdir).mkdir(parents=True, exist_ok=True)

            # sigmoid
            # text = [p+'。'+Disease_Book[p] for p in pathologies]
            
            # print(add_text)
            text_tokens = tokenizer(pathologies_all+[add_text[0]], return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            text_latents = text_latents.unsqueeze(1)
            probs = classifier(image_latents, text_latents)
            # text_latents = text_latents.unsqueeze(0)
            # print('Validation text latents:',text_latents.shape, image_embeds.shape)
            # probs = classifier(image_embeds, text_latents, add_channel=1)

            # print('Validation Output:', output.shape)
            predictedlabels = probs.detach().cpu().numpy()[0]
            onehotlabels = onehotlabels.detach().cpu().numpy()[0]
            onehotlabels[onehotlabels==0.5]=0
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

        dfs = evaluate_internal(predictedall, realall, pathologies, plotdir)

        realall = np.rint(realall).astype(int)
        predictedall = np.rint(predictedall).astype(int)

        auc = np.round(dfs.iloc[0].to_numpy(), 4)
        auc_log = dict(zip(pathologies, auc))
        # mean_auc = np.mean(np.concatenate((auc[:11],auc[12:20],auc[21:-1])))
        mean_auc = np.mean(np.concatenate((auc[:19],auc[20:-1])))
        print('AUC:', mean_auc, auc_log)
        if mean_auc > best_auc:
            with open(f'{results_folder}/log.txt', 'a+') as f:
                f.write(f'AUC Score: {auc_log}\n')

            writer = pd.ExcelWriter(
                f'{plotdir}/ROC_AUC.xlsx', engine='xlsxwriter')
            dfs.iloc[0] = auc * 100
            dfs.to_excel(writer, sheet_name='Sheet1', index=False)
            writer.close()
        
        threshs = torch.FloatTensor(np.round(dfs.iloc[1].to_numpy(), 6)[:-1]).to(device)

        return mean_auc, threshs


def validating_retrieval(model, tokenizer, valid_ds, valid_dl, device, results_folder, text_latents_arr, label_file, best_auc):
    print("=== Validating ===")
    plotdir = str(results_folder / 'Validation')
    Path(plotdir).mkdir(parents=True, exist_ok=True)
    # text_latents_arr=np.load(join(plotdir,'image_latents.npz'))['data']
    text_latents_arr=text_latents_arr.to(device)
    
    lf = pd.read_excel(label_file)
    labels_arr = lf.iloc[:,1:-1].values
    labels_arr=torch.FloatTensor(labels_arr).to(device)
    
    with torch.no_grad():
        pathologies = valid_ds.level_diseases+['其他疾病']

        model.eval()
        predictedall = []
        realall = []
        proball = []

        val_cases = []
        for i, batch in tqdm.tqdm(enumerate(valid_dl), total=len(valid_dl)):
            torch.cuda.empty_cache()

            valid_data, add_text, onehotlabels, name_acc = batch
            # if not onehotlabels.any():
            #     continue
            valid_data = valid_data.to(device)

            if "module" in model.__dict__:
                model = model.module
            
            # print(add_text)
            text_tokens = tokenizer(pathologies_all+[add_text[0]], return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
            text_latents, image_latents, image_embeds = model(text_tokens, valid_data,  device=device, return_latents=True)
            
            probs=retrieval_process(image_latents, text_latents_arr, labels_arr, 2000)
            predictedlabels = probs.detach().cpu().numpy()

            onehotlabels = onehotlabels.detach().cpu().numpy()[0]
            
            onehotlabels=smooth_gt_label(predictedlabels, onehotlabels)
            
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
        mean_auc = np.mean(np.concatenate((auc[:19],auc[20:-1])))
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
        image_encoder = CTViT(#TODO modify the code here
            dim=512,
            image_size=256,
            patch_size=32,
            num_heads = 32,
            ffw_mult = 4,
            use_hinge_loss = True,
            num_layers=6,
            num_latents=256,)
        print('here we got a ViT encoder')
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

    if args.use_CTSigLIP:
        clip = CTSigLIP(
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            dim_image=32768*4,    # 64*512 (48/6, 256/32)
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
            dim_image=32768*5,    # 64*512 (48/6, 256/32)
            dim_text=1024,  # chinese bert
            dim_latent=512,
            # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
            extra_latent_projection=False,
            use_mlm=False,
            downsample_image_embeds=False,
            use_all_token_embeds=False)

    # Load pretrained weights
    if hasattr(args, 'pretrained'):#TODO we can load pre-trained clip weights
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

    # Initialize Classifier
    classifier = TextGuideImageClassifier(clip.dim_latent, device, num_heads=8)
    if hasattr(args, 'cls_pretrained'):
        print('Load Classifier Pretrained')
        classifier.load_state_dict(torch.load(Path(args.cls_pretrained)))
    classifier.to(device)

    return tokenizer, text_encoder, clip, classifier


def get_text_features(input_text, tokenizer, text_encoder, device):
    text_tokens = tokenizer(
        input_text, return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(
        device)
    text_features = text_encoder(
        input_ids=text_tokens['input_ids'], attention_mask=text_tokens['attention_mask'])  # (**encoded_inputs)
    text_features = text_features.last_hidden_state[:, 0, :].to(device)
    return text_features


def cover_up_text(text, rate=0.2):
    for i in range(len(text)):
        t=text[i]
        if random.uniform(0,1)<rate:
            text[i]=''
        elif random.uniform(0,1)<0.5:
            imp_find=t.split('诊断：')[-1]
            imp,find=imp_find.split('影像：')
            sentences=imp.split('。')[:-1]
            sentences+=find.split('。')[:-1]
            random.shuffle(sentences)
            cut_ind=max(1,int(len(sentences)*rate))
            text[i]='。'.join(sentences[:cut_ind])
    return text


def init_threshold(label_file):
    df=pd.read_excel(label_file)
    lrr=df.iloc[:,1:-1].values
    threshs=(lrr.sum(0)/len(df)).round(4)
    
    return threshs

def finetune(args):
    print('Fine-tuning end-to-end')
    device = torch.device('cuda', args.gpu_id)
    tokenizer, text_encoder, model, classifier = init_model(args, device)

    ds = MultiMR_ReportDataset(data_folder=args.data_train, data_list_file=args.reports_file_train,
                               target_shape=args.target_shape, target_spacing=args.target_spacing,
                               label_file=args.labels_file_train, modal_channels=args.modal_channels, use_mask=args.use_mask)# refine the dataset here
    index_dict, neg_dict = disease_index(args.labels_file_train, tree)
    sampler = EpochConcateSampler_balance(args.epochs, index_dict, neg_dict)
    dl = DataLoader(ds, num_workers=4, batch_size=args.batch_size, sampler=sampler)
    num_batches = len(dl)

    valid_ds = MultiMR_ReportDataset_Infer(
        data_folder=args.data_valid, data_list_file=args.reports_file_valid, label_file=args.labels_file_valid, 
        target_shape=args.target_shape, target_spacing=args.target_spacing, modal_channels=args.modal_channels, use_mask=args.use_mask)
    valid_dl = DataLoader(valid_ds, num_workers=8, batch_size=1, shuffle=False)

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_steps, gamma=0.9, last_epoch=-1)
    
    disease_features=get_text_features(pathologies_all, tokenizer, text_encoder, device)
    

    os.makedirs(args.save, exist_ok=True)
    with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
        f.write(
            f'Finetune and save at: {os.path.basename(args.save)}, Batch size: {args.batch_size}, LR: {args.lr}\n')

    best_auc = 0.6
    auc_mean = 0.0
    threshs=torch.FloatTensor(init_threshold(args.labels_file_train)).to(device)
    # for epoch in range(args.epochs):
    for epoch in range(1):
        for i, batch in enumerate(dl):
            old_params = {name: param.clone().detach() for name, param in model.named_parameters()}
            torch.cuda.empty_cache()
            model.train()
            classifier.train()
            start_time = time.time()
            step = i + epoch * num_batches

            inputs, text, labels, add_text = batch
            
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            cur_tokens = tokenizer(
                list(text), return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)

            clip_loss, image_latents, text_latents = model(cur_tokens, inputs, device=device, return_latents=False, return_loss=True)
            print(image_latents.mean(), image_latents.std(), image_latents.norm(dim=-1).mean())
            print(text_latents.mean(), text_latents.std(), text_latents.norm(dim=-1).mean())
            
             
            with torch.no_grad():
                disease_latents = model.to_text_latent(disease_features)
                disease_latents = F.normalize(disease_latents, dim=-1)
            disease_latents = disease_latents.unsqueeze(1).repeat(1, text_latents.size(0), 1)
                
            if args.add_text:
                with torch.no_grad():
                    # 随机遮盖/使用add text/model.eval()
                    # print('Before Cut:',text)
                    # covered_text=cover_up_text(list(text))
                    # print('After Cut:',covered_text)
                    cur_tokens = tokenizer(list(add_text), return_tensors="pt", padding="max_length", truncation=True, max_length=512).to(device)
                    _,text_latents, image_embeds = model(cur_tokens, inputs,  device=device, return_latents=True)
                    
                    print('CLIP output text latents:',text_latents.shape,'Disease Features:',disease_features.shape, 'Disease Latents:',disease_latents.shape)
                    text_latents=torch.cat((disease_latents, text_latents.unsqueeze(0)), dim=0)
                    # disease_latents = disease_latents.unsqueeze(0).repeat(args.batch_size, 1, 1)
                    # text_latents=torch.cat((disease_latents, text_latents.unsqueeze(1)), dim=1)
            else:
                text_latents=disease_latents
            print('Classifier Input text latents:', text_latents.shape)
            
            loss, bce_loss, aff_loss, exc_loss = classifier(image_latents, text_latents, return_loss=True, targets=labels, threshs=threshs)
            # loss, bce_loss, aff_loss, exc_loss = classifier(image_embeds, text_latents, add_channel=1, return_loss=True, targets=labels)
            if args.supervision_clip:
                # loss+= clip_loss
                loss = loss
                # loss=clip_loss
            
            loss_data = loss.item()

            optimizer.zero_grad()
            # if (labels.sum(0)[ds.Less_Disease_ID]>0).any():
            loss.backward(retain_graph=True)
            optimizer.step()
            scheduler.step()
            
            # 检查参数是否有更新
            if args.check_params_update:  
                for name, param in model.named_parameters():  
                    if param.requires_grad:  # 只检查需要梯度的参数  
                        is_different = not torch.equal(old_params[name], param)  
                        print(f'{name}: {"Updated" if is_different else "Not Updated"}')  
                        if is_different:  
                            # 打印参数变化的范围  
                            diff = (param - old_params[name]).abs()  
                            print(f'Max change: {diff.max().item():.8f}, Mean change: {diff.mean().item():.8f}')

            lr_i = get_lr(optimizer)
            batch_time = time.time() - start_time
            percent_complete = 100 * i / len(dl)
            print(
                f"Train Epoch: {epoch} [{percent_complete:.0f}% {i}/{len(dl)}], Batch time {batch_time:.3f}, LR: {lr_i:.6f}, "
                f"Loss: {loss_data:.4f}, CLIP loss:{clip_loss.item():.4f}, BCE loss:{bce_loss:.4f}, Affiliation loss:{aff_loss:.4f}, Exclusive Loss:{exc_loss:.4f}", flush=True
            )
            print(f"Loss: {loss_data:.4f}")
            with open(os.path.join(args.save, 'log.txt'), 'a+') as f:
                f.write(f'Epoch: {epoch}, Btach: {i}, Loss: {loss_data:.6f}\n')

            if step % args.save_every_batch == 0:
                os.makedirs(args.save, exist_ok=True)

                # Access the underlying model to avoid the 'module.' prefix in state_dict keys
                model_to_save = model.module if hasattr(model, 'module') else model
                cls_to_save = classifier.module if hasattr(classifier, 'module') else classifier

                if i == 0 and epoch == 0:
                    continue

                print('=== Saving model ===')
                # Save the state_dict of the unwrapped model
                # torch.save(model_to_save.state_dict(), os.path.join(args.save, f'clip_ft_latest_step{i}.pt'))
                torch.save(model_to_save.state_dict(), os.path.join(args.save, f'clip_total_latest1.pt'))

                # Save classifier
                # torch.save(cls_to_save.state_dict(), os.path.join(args.save, f'classifier_latest.pt'))

                auc_mean, new_threshs = validating(model, classifier, tokenizer,
                                      valid_ds, valid_dl, device, Path(args.save), best_auc)
                print('Last Thresholds:',threshs)
                print('New Thresholds:',new_threshs)
                
                # print('Latents Shape:',latents_arr.shape)
                # auc_mean = validating_retrieval(model, tokenizer, valid_ds, valid_dl, device, 
                #                                 Path(args.save), latents_arr, args.labels_file_train, best_auc)

                # Update Best model
                if auc_mean > best_auc and step>args.save_every_batch:
                    # latents_arr=latents_arr.numpy()
                    # np.savez(os.path.join(args.save,'Validation','latents.npz'), data=latents_arr)
                    print('='*10,'Best Epoch. Update Thresholds')
                    nan_inf=torch.isnan(new_threshs) | torch.isinf(new_threshs)
                    threshs[~nan_inf] = new_threshs[~nan_inf]
                    best_auc = auc_mean
                    shutil.copyfile(os.path.join(args.save, 'clip_total_latest1.pt'), os.path.join(args.save, 'clip_total_best.pt'))
                    # shutil.copyfile(os.path.join(args.save, 'classifier_latest.pt'), os.path.join(args.save, 'classifier_best.pt'))


class E2E_Args:
    use_flagemb = False
    use_CTSigLIP =False
    use_bias = False
    freeze_text_encoder = False
    freeze_image_encoder = False
    supervision_clip = True
    modal_channels=4
    use_mask=False
    add_text=False
    image_encoder='vit'
    # image_encoder='cnn'
    check_params_update=False
    
    folder_name='ctclip_soft_filter_vit_cliponly'
    
    # pretrained = f"/fulltime/MR_BRAIN_LM/results/results/ctclip_soft_filter_cnn_cliponly/clip_total_latest.pt"
    
    gpu_id = 0
    lr = 1e-3
    wd = 1e-4
    # warmup_length = 500
    epochs = 100
    data_train = "/Project/MR_BRAIN_LM/project/data"
    data_valid = "/Project/MR_BRAIN_LM/project/data"
    
    reports_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/train3.xlsx"
    reports_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/val3.xlsx"
    reports_file_valid = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/val3.xlsx"
    labels_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/train3_labels.xlsx"
    labels_file_train = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/val3_labels.xlsx"
    labels_file_valid = "/fulltime/MR_BRAIN_LM/preprocess/sentence123/filter/val3_labels.xlsx"
    
    batch_size = 32
    save = f"/yuxiao.liu/saved_model"
    save_every_batch = 1000
    lr_steps = 5000


if __name__ == '__main__':
    
    args = E2E_Args()
    if args.image_encoder=='vit':# refine the code here
        args.modal_channels=5
        args.target_shape=[48, 256, 256]
        args.target_spacing=[3., 1., 1.]
        # args.pretrained = f"/fulltime/MR_BRAIN_LM/results/results/ctclip_add_text_soft/clip_large_best.pt"
    elif args.image_encoder=='cnn':
        args.modal_channels=5
        args.target_shape=[32, 512, 512]
        args.target_spacing=[5., 0.5, 0.5]
        # args.pretrained = f"/fulltime/MR_BRAIN_LM/results/results/ctclip_soft_filter_cnn_cliponly/clip_total_latest.pt"
    
    finetune(args)
    
