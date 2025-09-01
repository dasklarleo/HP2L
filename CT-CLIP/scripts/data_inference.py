import os
import glob
import json
import torch
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from functools import partial
import torch.nn.functional as F
import nibabel as nib
import tqdm
from collections import defaultdict
import random
import SimpleITK as sitk

Disease_Book = {'白质脱髓鞘': '见条片状稍长T1稍长T2信号影，FLAIR呈高信号，DWI呈稍高信号，ADC呈等信号。',
                '腔隙灶': '见斑点状等T1稍长T2信号影，FLAIR呈低信号或外高内低信号，DWI呈等信号，增强扫描未见异常强化。',
                '急性脑梗塞': '可见片状长T1长T2信号影，FLAIR呈高信号，DWI呈高信号，ADC呈低信号。',
                '软化灶': '可见片状长T1长T2信号影，FLAIR呈外高内低信号，DWI呈等或低信号。',
                '脑膜瘤': '见团状等或稍长T1混杂T2信号影，FLAIR呈等或稍高信号，DWI呈稍高信号，ADC呈等信号，大小约，边界欠清，增强后强化，可见脑膜尾征，周围见水肿。',
                '胶质瘤': '见团片状稍长T1长T2信号影，FLAIR呈高信号，边界欠清，DWI病变中心呈稍高信号，增强扫描见强化，病变区脑沟变浅模糊，脑回肿胀，脑室受压。',
                '转移瘤': '圆形环形短混杂T1长混杂T2信号影，FLAIR呈混杂信号影，增强可见不均匀结节样强化；病灶周围可见片状FLAIR高信号影。',
                '动脉瘤': '动脉见小丘状瘤样突起影。',
                '血管瘤': '见团块状混杂信号，异常信号，信号结节，混杂T1、T2信号，DWI呈低信号，海绵状',
                '脑实质出血': '见团片状混杂短T1等T2信号，FLAIR长混杂高低信号，DWI呈边缘高信号，SWI低信号',
                '脑膜出血': '颅板下条片状混杂稍长T1长T2信号影，弧形新月形脑脊液信号影。',
                '脑萎缩': '脑室系统未见或稍扩大，脑沟裂稍增宽加深，中线居中。',
                '脑积水': '脑室受压，脑室扩大增宽。',
                '空泡蝶鞍': '垂体变扁变薄并位于鞍底，蝶鞍空虚、鞍窝内见长T1长T2脑脊液信号。',
                '老年脑改变': '脑室系统未见明显扩大，脑沟裂、脑池稍增宽增深，中线结构居中。',
                '儿童脑发育异常': '双侧大脑半球皮层变薄，脑沟回较少，边缘模糊。',
                '脑白质高信号': '白质见斑点状等T1稍长T2信号影，FLAIR呈高信号，DWI呈等信号。',
                '未见异常': '双侧大脑半球对称，灰白质对比自然，增强扫描未见明显异常强化；脑室系统未见明显扩大，脑沟裂、脑池未见明显增宽增深，中线结构居中。'
                }


Disease_Level_Tree = {}


def resample_tensor(tensor, current_spacing, target_spacing, mode='trilinear'):

    # Calculate new dimensions
    original_shape = tensor.shape[2:]
    scaling_factors = [current_spacing[i] / target_spacing[i]
                       for i in range(len(original_shape))]
    new_shape = [int(original_shape[i] * scaling_factors[i])
                 for i in range(len(original_shape))]
    # Resize the tensor
    resized_tensor = F.interpolate(
        tensor, size=new_shape, mode=mode)
    return resized_tensor


class MultiMR_ReportDataset_Infer(Dataset):
    def __init__(self, data_folder, data_list_file, label_file="labels.xlsx", target_shape=[32,512,512], target_spacing=[5.,0.5, 0.5], modal_channels=5, use_mask=False):
        self.data_folder = data_folder
        df = pd.read_excel(data_list_file)
        self.data_list = df.to_dict('records')
        self.modalities = df.columns[1:1+modal_channels]
        self.target_shape = target_shape
        self.target_spacing = target_spacing
        lf = pd.read_excel(label_file)
        self.level_diseases = list(lf.columns[1:-1])
        # self.labels_dict = dict(zip(lf.case, lf[self.level_diseases].values))
        ## for group labels
        self.labels_dict={c:lf[lf.case==c].iloc[:,1:-1].values for c in lf.case.unique()}
        self.return_group=False
        # self.organize_diseases(lf)
        
        self.use_mask=use_mask

    def __len__(self):
        return len(self.data_list)

    def organize_diseases(self, lf):

        self.disease_index_dict = defaultdict(list)
        for i, ll in lf.iterrows():
            for j, d in enumerate(ll[self.diseases].values):
                if d == 1:
                    self.disease_index_dict[self.diseases[j]].append(i)

    def read_and_preprocess(self, img_path):
        # nib_data = nib.load(img_path)
        # img_data = nib_data.get_fdata()
        img = sitk.ReadImage(img_path)
        img_data = sitk.GetArrayFromImage(img)

        # Normalize [-1, 1]
        min_value, max_value = np.quantile(img_data, [0.001, 0.999])
        img_data = np.clip(img_data, min_value, max_value)
        if (max_value-min_value) == 0:
            print('0 Value:', img_path)
        img_data = (img_data-min_value)/(max_value-min_value+1e-9)*2-1

        tensor = torch.FloatTensor(img_data)
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        # Resample
        # old_spacing = nib_data.header.get_zooms()
        old_spacing = img.GetSpacing()[::-1]
        # print('Val Pre Resampe Shape:',tensor.shape)
        tensor = resample_tensor(tensor, old_spacing, self.target_spacing)
        # print('Val After Resampe Shape:',tensor.shape)

        tensor = tensor.squeeze()
        # Extract dimensions
        h, w, d = tensor.shape
        # Calculate cropping/padding values for height, width, and depth
        dh, dw, dd = self.target_shape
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

    def read_and_preprocess_mask(self, img_path):
        nib_data = nib.load(img_path)
        img_data = nib_data.get_fdata()
        # img = md.read_image(img_path)
        # img_data = img.to_numpy()


        tensor = torch.FloatTensor(img_data)
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        # Resample
        old_spacing = nib_data.header.get_zooms()
        # old_spacing = img.spacing()
        tensor = resample_tensor(tensor, old_spacing, self.target_spacing, mode='nearest')

        # Normalize [-1, 1]
        min_value, max_value = img_data.min(), img_data.max()
        # img_data = np.clip(img_data, min_value, max_value)
        if (max_value-min_value) == 0:
            print('0 Value:', img_path)
        img_data = (img_data-min_value)/(max_value-min_value+1e-9)*2-1
        
        tensor = tensor.squeeze()
        # Extract dimensions
        h, w, d = tensor.shape
        # Calculate cropping/padding values for height, width, and depth
        dh, dw, dd = self.target_shape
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
    
    def __getitem__(self, index):
        sample = self.data_list[index]
        # class_ind = random.choice(range(self.disease_num))
        # sample_ind = random.choice(self.disease_index_dict[self.disease[class_ind]])
        # sample = self.data_list[sample_ind]
        case = sample['case']
        images = []
        for m in self.modalities:
            file_name = sample[m]+'.nii.gz'
            img_path = os.path.join(self.data_folder, case, file_name)
            if not os.path.exists(img_path):
                # empty image filling 0 or -1
                img = torch.zeros(self.target_shape)
            else:
                try:
                    img = self.read_and_preprocess(img_path)
                except Exception as e:
                    print('Load Error: ', img_path, e)
                    img = torch.zeros(self.target_shape)
            # img = img.permute(2, 0, 1)  # z, x, y
            # img = img.permute(2, 1, 0)  # z, y, x
            img = img.unsqueeze(0)
            images.append(img)
        if self.use_mask:
            img_path=os.path.join(os.path.dirname(self.data_folder), 'data_csvd', case, sample['mask']+'.nii.gz')
            if not os.path.exists(img_path):
                # empty image filling 0 or -1
                print('Default Empty image:', img_path)
                img = torch.zeros(self.target_shape)
            else:
                try:
                    img = self.read_and_preprocess_mask(img_path)
                except Exception as e:
                    print('Load Error: ', img_path, e)
                    img = torch.zeros(self.target_shape)
            # img = img.permute(2, 0, 1)  # z, x, y
            img = img.permute(2, 1, 0)  # z, y, x
            img = img.unsqueeze(0)
            images.append(img)

        video_tensor = torch.cat(images, dim=0)
        # diff=[(video_tensor[i]>0).sum() for i in range(5)]

        add_text = ''
        # for col in ['wmh','la','rssi']:
        #     if isinstance(sample[col], str):
        #         add_text += sample[col]
        #         if col!='wmh':
        #             add_text+='。'
        # input_text = cls_str+sample['findings']
        input_text = add_text
        input_text = input_text.replace('\n', '')
        input_text = input_text.replace('"', '')
        input_text = input_text.replace('\'', ' ')
        input_text = input_text.replace('(', '')
        input_text = input_text.replace(')', '')

        # Unkown: all zero
        # target_labels = self.labels_dict.get(case)
        group_labels=self.labels_dict[case]
        target_labels=group_labels.max(0)
        target_labels = torch.FloatTensor(target_labels)

        if self.return_group:
            return video_tensor, input_text, target_labels, case, group_labels
        else:
            return video_tensor, input_text, target_labels, case



class CTReportDatasetinfer(Dataset):
    def __init__(self, data_folder, csv_file, min_slices=20, resize_dim=500, force_num_frames=True, labels = "labels.csv"):
        self.data_folder = data_folder
        self.min_slices = min_slices
        self.labels = labels
        self.accession_to_text = self.load_accession_text(csv_file)
        self.paths=[]
        self.samples = self.prepare_samples()
        print('len samples: {}'.format(len(self.samples)))
        print(self.samples[0])
        self.transform = transforms.Compose([
            transforms.Resize((resize_dim,resize_dim)),
            transforms.ToTensor()
        ])
        self.nii_to_tensor = partial(self.nii_img_to_tensor, transform = self.transform)

    def load_accession_text(self, csv_file):
        print('csv: {}'.format(csv_file))
        df = pd.read_csv(csv_file)
        accession_to_text = {}
        for index, row in df.iterrows():
            accession_to_text[row['VolumeName']] = row["Findings_EN"],row['Impressions_EN']
        return accession_to_text


    def prepare_samples(self):
        samples = []
        patient_folders = glob.glob(os.path.join(self.data_folder, '*'))

        # Read labels once outside the loop
        test_df = pd.read_csv(self.labels)
        test_label_cols = list(test_df.columns[1:])
        test_df['one_hot_labels'] = list(test_df[test_label_cols].values)

        for patient_folder in tqdm.tqdm(patient_folders):
            accession_folders = glob.glob(os.path.join(patient_folder, '*'))

            for accession_folder in accession_folders:
                nii_files = glob.glob(os.path.join(accession_folder, '*.npz'))

                for nii_file in nii_files:
                    accession_number = nii_file.split("/")[-1]

                    accession_number = accession_number.replace(".npz", ".nii.gz")
                    if accession_number not in self.accession_to_text:
                        continue

                    impression_text = self.accession_to_text[accession_number]
                    text_final = ""
                    for text in list(impression_text):
                        text = str(text)
                        if text == "Not given.":
                            text = ""

                        text_final = text_final + text

                    onehotlabels = test_df[test_df["VolumeName"] == accession_number]["one_hot_labels"].values
                    if len(onehotlabels) > 0:
                        samples.append((nii_file, text_final, onehotlabels[0]))
                        self.paths.append(nii_file)
        return samples

    def __len__(self):
        return len(self.samples)

    def nii_img_to_tensor(self, path, transform):
        img_data = np.load(path)['arr_0']
        img_data= np.transpose(img_data, (1, 2, 0))
        img_data = img_data*1000
        hu_min, hu_max = -1000, 200
        img_data = np.clip(img_data, hu_min, hu_max)

        img_data = (((img_data+400 ) / 600)).astype(np.float32)
        slices=[]

        tensor = torch.tensor(img_data)
        # Get the dimensions of the input tensor
        target_shape = (480,480,240)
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

        tensor = torch.nn.functional.pad(tensor, (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after), value=-1)


        tensor = tensor.permute(2, 0, 1)

        tensor = tensor.unsqueeze(0)

        return tensor

    def __getitem__(self, index):
        nii_file, input_text, onehotlabels = self.samples[index]
        video_tensor = self.nii_to_tensor(nii_file)
        input_text = input_text.replace('"', '')  
        input_text = input_text.replace('\'', '')  
        input_text = input_text.replace('(', '')  
        input_text = input_text.replace(')', '')  
        name_acc = nii_file.split("/")[-2]
        return video_tensor, input_text, onehotlabels, name_acc


if __name__ == "__main__":
    data_folder = "/data/xintong/maui/MR_BRAIN_LM/project/data/"
    train_file = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val.xlsx"
    label_file = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/labels.xlsx"
    dataset = MultiMR_ReportDataset_Infer(data_folder, train_file, label_file)
    dl = DataLoader(dataset, num_workers=8, batch_size=1, shuffle=False)
    for v, t, l, c in dl:
        print(c, v.size(), t)
        print(l)
