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
import random
from collections import defaultdict
import SimpleITK as sitk
# from ct_clip.multilabel_tree_cls import MR_Brain_Disease_Tree
# from ct_clip.multilabel_tree_cls_detail import MR_Brain_Disease_Tree # 新类别：脑积水，慢性梗塞&软化灶分开，血管瘤&血管畸形分开

# tree = MR_Brain_Disease_Tree()


def add_gaussian_noise(tensor, mean=0, std=0.01):
    noise = torch.randn(tensor.size()) * std + mean
    noisy_tensor = tensor + noise
    return noisy_tensor

def colorjitter(tensor, brightness=0.05, contrast=0.1):
    """
    tensor: [-1, 1]
    """
    b=random.uniform(-brightness, brightness)
    c=random.uniform(-contrast, contrast)/2
    tensor=tensor+b
    tensor=torch.clip(tensor, c-1, 1-c)
    tensor=tensor/(1-c)
    return tensor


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


class MultiMR_ReportDataset(Dataset):
    def __init__(self, data_folder, data_list_file, label_file, target_shape=[32, 512, 512], target_spacing=[5., 0.5, 0.5], modal_channels=5, use_mask=False):
        self.data_folder = data_folder
        df = pd.read_excel(data_list_file)
        self.data_list = df.to_dict('records')
        self.modalities = df.columns[1:1+modal_channels]
        self.target_shape = target_shape
        self.target_spacing = target_spacing

        lf = pd.read_excel(label_file)
        self.level_diseases = list(lf.columns[1:-1])
        lrr=lf[self.level_diseases].values
        self.Less_Disease_ID=np.where(lrr.sum(0)<500)[0]
        # self.level_diseases[2], self.level_diseases[3] = self.level_diseases[3], self.level_diseases[2]
        self.labels_dict = dict(zip(lf.case, lf[self.level_diseases].values))
        
        self.use_mask=use_mask
        
        # self.transform=transforms.RandomApply([transforms.ColorJitter(contrast=0.1,brightness=0.05),
        #                                        transforms.RandomRotation(5),
        #                                        transforms.GaussianBlur(3)])


    def __len__(self):
        return len(self.data_list)

    def organize_diseases(self, lf):
        self.disease_index_dict = defaultdict(set)
        self.no_wmh_inds = set()
        self.wmh_only = set()
        for i, ll in lf.iterrows():
            code = ll[self.level_diseases].values
            if (code[2] == 1) and (code.sum() < 4):
                self.wmh_only.add(i)
                continue
            if ('其他疾病' not in ll[-1]) and ('脑白质高信号' not in ll[-1]) and ('未见异常' not in ll[-1]):
                # if code[2] == 0:
                self.no_wmh_inds.add(i)
            for d in self.diseases:
                if d in ll[-1]:
                    self.disease_index_dict[d].add(i)
        print('Only WMH Num:', len(self.wmh_only),
              '\nNo WMH Num:', len(self.no_wmh_inds))
        for k in self.diseases:
            print(k, ': ', len(self.disease_index_dict[k]))

    def cut_class_num(self, limit):
        used_inds = set()
        for k in self.diseases[-1::-1]:
            k_num = len(self.disease_index_dict[k])
            # 数量不够，有放回抽样
            if k_num < limit:
                k_inds = random.choices(
                    list(self.disease_index_dict[k]), k=min(k_num*2, limit))
            else:
                k_inds = random.sample(
                    list(self.disease_index_dict[k]), k=limit)
            used_inds.update(k_inds)
            print(f'Random Sample {k}: {len(k_inds)}/{k_num}')
        used_inds.update(random.sample(list(self.wmh_only), k=limit))
        self.less_data_list = [self.data_list[i] for i in used_inds]
        print(len(used_inds))

    def read_and_preprocess(self, img_path, do_trans=False):
        img = sitk.ReadImage(img_path)
        img_data = sitk.GetArrayFromImage(img)

        # Normalize [-1, 1]
        min_value, max_value = np.quantile(img_data, [0.001, 0.995])
        img_data = np.clip(img_data, min_value, max_value)
        if (max_value-min_value) == 0:
            print('0 Value:', img_path)
        img_data =((img_data-min_value)/(max_value-min_value+1e-9))*2-1

        tensor = torch.FloatTensor(img_data)
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        # Resample
        old_spacing = img.GetSpacing()[::-1]
        # print('Train Pre Resampe Shape:',tensor.shape)
        tensor = resample_tensor(tensor, old_spacing, self.target_spacing)
        # print('Train After Resampe Shape:',tensor.shape)

        tensor = tensor.squeeze()
        
        if do_trans:
            # tensor=self.transform(tensor)
            tensor=add_gaussian_noise(tensor)
            tensor=colorjitter(tensor)
        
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

        tensor = F.pad(tensor, (pad_d_before, pad_d_after, pad_w_before, pad_w_after, pad_h_before, pad_h_after), value=-1)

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
        """
        ## move to sampler
        if self.finetune:
            sample = self.less_data_list[index]
        else:
            # class_ind=-1
            if random.uniform(0, 1) > self.wmh_rate:
                if random.uniform(0, 1) > self.norm_rate:
                    sample_ind = random.choice(list(self.no_wmh_inds))
                else:
                    class_ind = random.choice(range(1, self.disease_num))
                    sample_ind = random.choice(
                        list(self.disease_index_dict[self.diseases[class_ind]]))
            else:
                sample_ind = random.choice(list(self.wmh_only))
            sample = self.data_list[sample_ind]
        # print('random choose: ', sample['class'])
        """
        sample = self.data_list[index]
        case = sample['case']
        images = []
        for m in self.modalities:
            file_name = sample[m]+'.nii.gz'
            img_path = os.path.join(self.data_folder, case, file_name)
            if not os.path.exists(img_path):
                # empty image filling 0 or -1
                print('Default Empty image:', img_path)
                img = torch.zeros(self.target_shape)
            else:
                try:
                    do_trans=(self.labels_dict[case][self.Less_Disease_ID]>0).any()
                    do_trans=False
                    img = self.read_and_preprocess(img_path, do_trans)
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
            # img = img.permute(2, 1, 0)  # z, y, x
            img = img.unsqueeze(0)
            images.append(img)
            
        video_tensor = torch.cat(images, dim=0)

        imp=sample['impression'] if isinstance(sample['impression'], str) else ''
        cls_str = sample['class']
        if not isinstance(cls_str, str):
            cls_str = imp
        
        find = sample['findings'] if isinstance(sample['findings'], str) else ''
        age=sample['age']
        sex=sample['sex']
        input_text = f'年龄：{age} 性别：{sex} 诊断：{imp} 影像：{find}'
        # input_text = f'诊断：{imp}'
        # input_text = f'诊断：{imp} 影像：{find}'
        
        add_text = ''
        for col in ['wmh','la','rssi']:
            if isinstance(sample[col], str):
                add_text += sample[col]
                if col!='wmh':
                    add_text+='。'
        # input_text = cls_str+find
        input_text = input_text.replace('\n', '')
        input_text = input_text.replace('"', '')
        input_text = input_text.replace('\'', ' ')
        input_text = input_text.replace('(', '')
        input_text = input_text.replace(')', '')

        target_labels = self.labels_dict.get(case)
        target_labels = torch.FloatTensor(target_labels)

        return video_tensor, input_text, target_labels, add_text


class CTReportDataset(Dataset):
    def __init__(self, data_folder, csv_file, min_slices=20, resize_dim=500, force_num_frames=True):
        self.data_folder = data_folder
        self.min_slices = min_slices
        self.accession_to_text = self.load_accession_text(csv_file)
        self.paths=[]
        self.samples = self.prepare_samples()
        percent = 100
        #num_files = int((len(self.samples) * percent) / 100)
        #self.samples = self.samples[:num_files]
        print(len(self.samples))



        #self.resize_dim = resize_dim
        #self.resize_transform = transforms.Resize((resize_dim, resize_dim))
        self.transform = transforms.Compose([
            transforms.Resize((resize_dim,resize_dim)),
            transforms.ToTensor()
        ])
        self.nii_to_tensor = partial(self.nii_img_to_tensor, transform = self.transform)

    def load_accession_text(self, csv_file):
        df = pd.read_csv(csv_file)
        accession_to_text = {}
        for index, row in df.iterrows():
            accession_to_text[row['VolumeName']] = row["Findings_EN"],row['Impressions_EN']

        return accession_to_text


    def prepare_samples(self):
        samples = []
        for patient_folder in tqdm.tqdm(glob.glob(os.path.join(self.data_folder, '*'))):
            for accession_folder in glob.glob(os.path.join(patient_folder, '*')):

                for nii_file in glob.glob(os.path.join(accession_folder, '*.npz')):
                    accession_number = nii_file.split("/")[-1]
                    accession_number = accession_number.replace(".npz", ".nii.gz")
                    if accession_number not in self.accession_to_text:
                        continue

                    impression_text = self.accession_to_text[accession_number]

                    if impression_text == "Not given.":
                        impression_text=""

                    input_text_concat = ""
                    for text in impression_text:
                        input_text_concat = input_text_concat + str(text)
                    input_text = f'{impression_text}'
                    samples.append((nii_file, input_text_concat))
                    self.paths.append(nii_file)
        return samples

    def __len__(self):
        return len(self.samples)

    def nii_img_to_tensor(self, path, transform):
        #nii_img = nib.load(str(path))
        try:
            img_data = np.load(path)['arr_0']
        except:
            img_data = np.load(path)["data"]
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
        nii_file, input_text = self.samples[index]
        video_tensor = self.nii_to_tensor(nii_file)
        input_text = input_text.replace('"', '')  
        input_text = input_text.replace('\'', '')  
        input_text = input_text.replace('(', '')  
        input_text = input_text.replace(')', '')  

        return video_tensor, input_text


if __name__ == "__main__":
    data_folder = "/data/xintong/maui/MR_BRAIN_LM/project/data/"
    train_file = "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val.xlsx"
    dataset = MultiMR_ReportDataset(data_folder, train_file)
    dl = DataLoader(dataset, num_workers=8, batch_size=2, shuffle=False)
    for v, t in dl:
        print(v.size(), t)
