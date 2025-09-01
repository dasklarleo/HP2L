import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


class TreeNode:
    def __init__(self, name, label=None, parent=None):
        self.name = name
        self.label = label
        self.child = []
        self.parent = parent

    def add_child(self, node):
        self.child.append(node)


class MR_Brain_Disease_Tree:
    def __init__(self):
        self.root = TreeNode('')
        self.disease_labels = dict()
        self._creat_recursive(brain_disease_dict, self.root)
        self.num_labels = len(self.disease_labels)
        self.path_name_label = dict()
        self.level_labels = []
        self.generate_path_label_map(self.root)

    def _creat_recursive(self, disease_dict, cur_node, label=0):
        offset = len(disease_dict)
        for c_names, cc_names in disease_dict.items():
            print('set label in level', c_names, label)
            self.disease_labels[c_names] = label
            next_node = TreeNode(c_names, label, parent=cur_node)
            cur_node.add_child(next_node)
            if len(cc_names) > 0:
                self._creat_recursive(
                    cc_names, next_node, label+offset)
            label += 1

    def generate_path_label_map(self, node, cur_path=[], cur_label=[]):
        if node.label is not None:
            cur_path = cur_path + [node.name]
            cur_label += [node.label]
        if len(node.child) == 0:
            paths_name = '，'.join(cur_path)+'。'
            self.path_name_label[cur_path[-1]] = (paths_name, cur_label)
            self.write_level_labels(cur_label)

        for child in node.children:
            self.level_labels[node.label] = node
            self.generate_path_label_map(child, cur_path, cur_label)
            cur_path, cur_label = [], []

    def write_level_labels(self, cur_labels):
        if len(cur_labels) == 1:
            return
        for i in range(len(cur_labels)-1):
            if len(self.level_labels) <= i:
                self.level_labels.append(defaultdict(list))
            self.level_labels[i][cur_labels[i]].append(cur_labels[i+1])

    def _load_recursive(self, pnode):
        if len(pnode.child) == 0:
            self.sub_class.append[pnode]
        else:
            for cnode in pnode.child:
                return self._load_recursive(cnode)


def find_case_paths(report):
    return


def flatten_level_label(label_idx_list, num_labels):
    flatten_labels = [0]*num_labels
    for idxs in label_idx_list:
        for i in idxs:
            flatten_labels[i] = 1
    return flatten_labels


tree = MR_Brain_Disease_Tree()
case_labels = []
case_classes = []
for p in case_paths:
    name, label = tree.path_name_label[p]
    case_labels.append(label)
    case_classes.append(name)
case_classes = '\n'.join(case_classes)
case_labels = flatten_level_label(case_labels, tree.num_labels)


class HierarchicalLoss(nn.Module):
    def __init__(self, level_labels):
        super(HierarchicalLoss, self).__init__()
        # self.criterion = nn.BCEWithLogitsLoss(reduction='mean')
        self.level_labels = level_labels
        self.levels = len(self.level_labels)

    def forward(self, probs, targets):
        """
        :param probs: (batch_size, num_labels)
        :param targets: (batch_size, num_labels)
        :return:
        """

        # 计算所有类的二元交叉熵损失
        bce_loss = F.binary_cross_entropy(probs, targets, reduction='none')

        # 初始化总损失
        loss = bce_loss.mean()

        # 计算每个大类的概率（小类概率的均值）
        parent_probs = {}
        up_level_loss = [0.0]*self.levels
        for i in range(self.levels):

            for parent, children in self.level_labels(i):
                parent_prob = probs[:, children].mean(dim=1)
                parent_probs[parent] = parent_prob

                parent_target = targets[:, parent]
                parent_loss = F.binary_cross_entropy(
                    parent_prob, parent_target, reduction='mean')
                up_level_loss[i] += parent_loss
            up_level_loss[i] /= len(self.level_labels[i])
            loss += up_level_loss[i]

        return loss, up_level_loss
