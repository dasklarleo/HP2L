import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict


brain_disease_dict = {
    '血管性': {
        '脑白质病变': {
            '腔隙灶': '',
            '脑白质高信号': '',
            '脱髓鞘': ''
        },
        '急性亚急性脑梗塞缺血灶': '',
        '陈旧软化灶': {
            '陈旧出血': '',
            '陈旧梗塞': '',
            '软化灶': '',
            '慢性梗塞': '',
        },
        '脑出血': {
            '蛛网膜下腔出血': '',
            '硬膜下外血肿': '',
            '急性慢性微出血灶': '',
        },
    },
    '血管瘤动静脉畸形': '',
    '退行性': {
        '老年性脑改变': '',
        '脑萎缩': '',
    },
    '占位性': {
        '肿瘤性': {
            '脑膜瘤': '',
            '胶质瘤': '',
            '转移瘤': '',
            '垂体瘤': '',
            '神经瘤': ''
        },
        '不明确占位': '',
    },
    '代谢中毒性': '',
    '海马异常': '',
    '蛛网膜囊肿': '',
    '发育不良和畸形': '',
    '炎症': '',
    '脑外伤': {
        '挫裂伤': '',
        '骨折': '',
        '创伤损伤': ''
    },
    '未见异常': ''
}

'''
class TreeNode:
    def __init__(self, name, label, parent=None):
        self.name = name
        self.label = label
        self.child = []
        self.parent = parent

    def add_child(self, node):
        self.child.append(node)


class MR_Brain_Disease_Tree:
    def __init__(self):
        self.root = TreeNode('MR_Brain')
        self._creat_recursive(brain_disease_dict, self.root)
        self.sub_class = []
        self.level_text = []

    def _creat_recursive(self, disease_dict, cur_node):
        for c_names, cc_names in disease_dict.items():
            next_node = TreeNode(c_names, parent=cur_node)
            cur_node.add_child(next_node)
            if len(cc_names) > 0:
                self._creat_recursive(cc_names, next_node)

    def _load_recursive(self, pnode):
        if len(pnode.child) == 0:
            self.sub_class.append[pnode]
        else:
            for cnode in pnode.child:
                return self._load_recursive(cnode)

    def flatten_last_layer(self):
        if len(self.sub_class) == 0:
            self._load_recursive(self.root)
        return self.sub_class

    def get_all_sub_level_text(self, node):
        # max_level=3
        text = []
        for i, c in enumerate(node.child):
            text.append(c.val)
            for cc in c.child:
                text[i] += cc.val

        return text

    def get_all_class_level_text(self, pnode, text=''):
        if len(pnode.child) == 0:
            self.level_text.append(text+'。')
        for cnode in pnode.child:
            text += cnode.val+'，'
            self.get_all_class_level_text(cnode, text)
            text = ''

    def main_class(self):
        return self.root.child

    def parent_is_root(self, node):
        return node.parent.parent is None
'''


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


class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(CrossAttention, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads)

    def forward(self, image_embed, text_embeds):
        # image_embed: (batch_size, embed_dim)
        # text_embeds: (num_texts, batch_size, embed_dim)
        image_embed = image_embed.unsqueeze(0)  # (1, batch_size, embed_dim)
        attn_output, _ = self.multihead_attn(
            image_embed, text_embeds, text_embeds)
        attn_output = attn_output.squeeze(0)  # (batch_size, embed_dim)
        return attn_output


class TextGuideImageClassifier(nn.Module):
    def __init__(self, img_embed_dim, text_embed_dim, num_classes, num_heads=8):
        super(TextGuideImageClassifier, self).__init__()
        self.cross_attention = CrossAttention(text_embed_dim, num_heads)
        self.fc = nn.Linear(text_embed_dim, num_classes)
        self.apply(self._init_weights)
        self.tree = MR_Brain_Disease_Tree()
        num_classes = self.tree.num_labels
        self.all_disease_text = [
            n for n, _ in self.tree.path_name_label.values()]
        self.to_visual_latent = nn.Linear(
            img_embed_dim, text_embed_dim, bias=False)

    def forward(self, image_embed, ):
        image_embed = self.to_visual_latent(image_embed)
        B = image_embed.shape[0]
        text = self.text_tokenizer(self.all_disease_text)
        text_embeds = self.text_encoder(text)
        text_embeds.unsqueeze(1).repeat(1, B, 1)
        # 交叉注意力: image Query, Text Key Value
        attn_output = self.cross_attention(image_embed, text_embeds)
        # 全连接层分类
        logits = self.fc(attn_output)
        probs = torch.sigmoid(logits)
        return probs

    @staticmethod
    def _init_weights(module):
        """Initialize weights like BERT - N(0.0, 0.02), bias = 0."""

        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

        elif isinstance(module, nn.MultiheadAttention):
            module.in_proj_weight.data.normal_(mean=0.0, std=0.02)
            module.out_proj.weight.data.normal_(mean=0.0, std=0.02)

        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(MultiHeadCrossAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, value, key, query, mask):
        N = query.shape[0]
        value_len, key_len, query_len = value.shape[1], key.shape[1], query.shape[1]

        # Split the embedding into self.heads different pieces
        values = self.values(value).view(
            N, value_len, self.heads, self.head_dim)
        keys = self.keys(key).view(N, key_len, self.heads, self.head_dim)
        queries = self.queries(query).view(
            N, query_len, self.heads, self.head_dim)

        values = values.permute(0, 2, 1, 3)
        keys = keys.permute(0, 2, 1, 3)
        queries = queries.permute(0, 2, 1, 3)

        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = torch.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)

        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            N, query_len, self.heads * self.head_dim
        )

        out = self.fc_out(out)
        out = torch.sigmoid(out)

        return out


class FeedForwardNetwork(nn.Module):
    def __init__(self, embed_size, hidden_size, dropout=0.1):
        super(FeedForwardNetwork, self).__init__()
        self.fc1 = nn.Linear(embed_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class MultiHeadCrossAttentionLayer(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super(MultiHeadCrossAttentionLayer, self).__init__()
        self.attention = MultiHeadCrossAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = FeedForwardNetwork(
            embed_size, forward_expansion * embed_size, dropout
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, value, key, query, mask):
        attention = self.attention(value, key, query, mask)
        x = self.dropout(self.norm1(attention + query))
        forward = self.feed_forward(x)
        out = self.dropout(self.norm2(forward + x))
        return out


class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads

        self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.fc_out = nn.Linear(heads * self.head_dim, embed_size)

    def forward(self, values, keys, query, mask):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        # Split the embedding into self.heads different pieces
        values = self.values(values).view(
            N, value_len, self.heads, self.head_dim)
        keys = self.keys(keys).view(N, key_len, self.heads, self.head_dim)
        queries = self.queries(query).view(
            N, query_len, self.heads, self.head_dim)

        values = values.permute(0, 2, 1, 3)
        keys = keys.permute(0, 2, 1, 3)
        queries = queries.permute(0, 2, 1, 3)

        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))

        attention = torch.softmax(energy / (self.embed_size ** (1 / 2)), dim=3)

        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
            N, query_len, self.heads * self.head_dim
        )

        out = self.fc_out(out)
        return out


# 使用示例
if __name__ == "__main__":
    embed_size = 256
    heads = 8
    seq_length = 10
    batch_size = 64

    values = torch.rand((batch_size, seq_length, embed_size))
    keys = torch.rand((batch_size, seq_length, embed_size))
    query = torch.rand((batch_size, seq_length, embed_size))
    mask = None

    self_attention = SelfAttention(embed_size, heads)
    out = self_attention(values, keys, query, mask)
    print(out.shape)  # should print: torch.Size([64, 10, 256])


class Multilabel_Tree_Classifier(nn.Moudule):
    def __init__(self, feature_dim, class_num, img_heads=8, text_heads=8):
        super(Multilabel_Tree_Classifier, self).__int__()

        self.text_encoder =
        self.out_fc = nn.Linear(feature_dim, class_num)
        self.apply(self._init_weights)

        self.tree = MR_Brain_Disease_Tree
        self.extract_text_features()

    def extract_text_features(self):
        # main_text = [c.val for c in self.tree.main_class]
        # self.main_text_feature = self.text_encoder(main_text)
        sub_text = [self.tree.get_all_sub_level_text(
            c) for c in self.tree.main_class]
        self.sub_text_feature = self.text_encoder(sub_text)
        print(main_text)
        print(sub_text)

    def forward(self, img_feature):
        img_feature

        # cross attention1: K、V: image feature --> multi head <==> Q: main class
        # cross attention2: K、V: image feature --> multi head(shared) <==> Q: main class --> multi head

        out = self.out_fc()
        sub_logits = torch.sigmoid(output_sub)
        main_logits = torch.sigmoid(output_main)
        return main_logits, sub_logits
