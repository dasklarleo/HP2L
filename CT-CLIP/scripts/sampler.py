from torch.utils.data.sampler import Sampler
import random
from itertools import chain
from collections import defaultdict
import pandas as pd
import numpy as np


def disease_index(label_file, tree):
    lf = pd.read_excel(label_file)
    diseases = list(tree.path_name_label.keys())+['其他疾病']
    # diseases = list(tree.path_name_label.keys())
    # diseases = ['脑白质高信号', '脑梗塞', '急性亚急性梗塞', '脑实质出血', '蛛网膜下腔出血', '硬膜下外血肿', '陈旧软化灶',
    #             '退行性', '脑萎缩', '占位性', '胶质瘤', '脑膜瘤', '转移瘤', 
    #             '脑外伤','脑积水', '代谢中毒性', '炎症与感染', '', '畸形', '发育不良', '未见异常']
    # diseases = list(tree.disease_labels.keys())
    # diseases.remove('血管性')

    disease_index_dict = defaultdict(set)
    neg_index_dict = defaultdict(set)

    for i, ll in lf.iterrows():
        for d in diseases[:-1]:
            if ll[d] > 0:
                disease_index_dict[d].add(i)
            elif ll[d]==0:
                # elif ll[1:-1].values.any():
                neg_index_dict[d].add(i)

        if not ll[diseases[:-1]].values.any():
            disease_index_dict[diseases[-1]].add(i)
            

        # for d in diseases:
        #     if d in ll[-1]:
        #         disease_index_dict[d].add(i)

    disease_index_dict = {
        k: list(disease_index_dict[k]) for k in disease_index_dict}
    neg_index_dict = {
        k: list(neg_index_dict[k]) for k in neg_index_dict}
    return disease_index_dict, neg_index_dict


class EpochConcateSampler_balance(Sampler):
    """Concatenate  all epoch index arrays into one index array.
    Arguments:
        data_source (Dataset): dataset to sample from
        epoch(int): epoch num
    """

    def __init__(self, epoch, index_dict, neg_dict):
        self.epoch = epoch
        self.index_dict = index_dict
        self.neg_dict = neg_dict
        # self.class_length = [len(index_dict[label]) for label in index_dict]
        # self.data_length = min(self.class_length) * len(index_dict)
        self.class_length = [min(len(index_dict[label]), 10000) for label in index_dict]
        self.data_length=sum(self.class_length)
        print({label: len(index_dict[label]) for label in index_dict})

    def cross_list(self, index_dict):
        class_list = [index_dict[label] for label in index_dict]
        # tmp = list(chain.from_iterable(zip(*class_list)))
        tmp = list(zip(*class_list))
        tmp = np.array(tmp).transpose(1, 0)
        np.random.shuffle(tmp)
        tmp = tmp.transpose(1, 0).flatten().tolist()
        return tmp
    
    def cross_weight(self, index_dict):
        class_list=[index_dict[label][:num] for label,num in zip(index_dict.keys(), self.class_length)]
        batch=4
        tmp = list(chain.from_iterable(class_list))
        random.shuffle(tmp)
        return tmp        

    def pos_neg_pair(self, index_dict, neg_dict):
        pair_list = [list(chain.from_iterable(
            zip(index_dict[k], neg_dict[k]))) for k in index_dict]
        min_length = min(self.class_length)*2
        pair_list = [p[:min_length] for p in pair_list]
        random.shuffle(pair_list)
        return list(chain.from_iterable(pair_list))

    def pos_neg_pair_mix(self, index_dict, neg_dict):
        # min_length = min(self.class_length)*2
        pair_list = []
        i=0
        for k in index_dict:
            k_list = list(zip(index_dict[k], neg_dict[k]))
            pair_list.extend(k_list[:self.class_length[i]])
            i+=1
        random.shuffle(pair_list)
        return list(chain.from_iterable(pair_list))

    def __iter__(self):
        index_all = []
        for i in range(self.epoch):
            index_dict = self.index_dict
            neg_dict = self.neg_dict
            for k in index_dict.keys():
                random.shuffle(index_dict[k])
                # random.shuffle(neg_dict[k])
            tmp = self.cross_list(index_dict)
            # tmp = self.cross_weight(index_dict)
            # tmp = self.pos_neg_pair_mix(index_dict, neg_dict)
            # random.shuffle(tmp)
            index_all += tmp
        return iter(index_all)

    def __len__(self):
        return self.data_length * self.epoch
