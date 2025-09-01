# -*- coding: UTF-8 -*-
from eval import evaluate_internal, cal_auc, cal_f1_acc
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, multilabel_confusion_matrix
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.font_manager
import os
from os.path import join

from ct_clip.multilabel_tree_cls import MR_Brain_Disease_Tree, brain_disease_dict

tree = MR_Brain_Disease_Tree()
level0 = list(brain_disease_dict.keys())
tree.assign_mutually_exclusive(level0[:-1], level0[-1:])


# mpl.rcParams['axes.unicode_minus'] = False


def print_cm_each_label():
    df0 = pd.read_excel(
        "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese2/Validation/pred_prob0.xlsx")
    df1 = pd.read_excel(
        "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese2/Validation/pred_prob1.xlsx")
    classes = df1.columns[1:]
    pred0 = df0[classes].values[:-2]
    pred1 = df1[classes].values[:-2]
    pred = np.vstack((pred0, pred1))
    pred[pred > 0.5] = 1
    pred[pred != 1] = 0
    lf = pd.read_excel(
        "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val_newclass_labels.xlsx")
    real = lf[classes].values
    print(pred.shape, real.shape)
    for i, c in enumerate(classes):
        cfi = confusion_matrix(real[:, i].flatten(), pred[:, i].flatten())
        f1 = f1_score(real[:, i], pred[:, i], average='binary')
        acc = accuracy_score(real[:, i].flatten(), pred[:, i].flatten())
        print(c, '\n', cfi, '\nF1, ACC:', f1, acc)

def plot_bar(preds, cols, title, save_path):
    plt.rcParams['font.family'] = ['sans-serif']
    plt.rcParams['font.sans-serif'] = ['SIMHEI']
    plt.title(title)
    x=range(len(cols))
    width=0.2
    for i,p in enumerate(preds):
        data=fp.sum(0)
        plt.bar(x+width*i, data)
    plt.xticks(x,labels=cols,rotation=0)
    plt.savefig(save_path)


def plt_cm(cm, class_names, title='',save_path='./confusion_matrix.png'):
    plt.figure(figsize=(10, 10))
    # ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    ax = sns.heatmap(cm, cmap="Blues")
    # font = FontProperties(fname="SimHei.tff")
    ax.xaxis.tick_top()
    ax.set_xticklabels(class_names, rotation=45, ha='left')
    ax.set_yticklabels(class_names, rotation=0, ha='right')
    plt.rcParams['font.family'] = ['sans-serif']
    plt.rcParams['font.sans-serif'] = ['SIMHEI']
    plt.xlabel('Predicted', fontsize=16)
    plt.ylabel('True', fontsize=16)
    # plt.set_title(title)
    # plt.savefig(
    #     "/data/xintong/Projects/LargeModel/train_val_dataset/fp_fn_cases1/confusion_matrix.png")
    plt.savefig(save_path)
    plt.close()
    
def multi_label_cm(save_path):
    # df0 = pd.read_excel(
    #     "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese2/Validation/pred_prob0.xlsx")
    # df1 = pd.read_excel(
    #     "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese2/Validation/pred_prob1.xlsx")
    # classes = df1.columns[1:]
    # # classes = sorted(tree.disease_labels.keys(), key=lambda x: tree.disease_labels[x])
    # pred0 = df0[classes].values[:-2]
    # pred1 = df1[classes].values[:-2]
    # pred = np.vstack((pred0, pred1))
    # pred[pred > 0.5] = 1
    # pred[pred != 1] = 0
    # lf = pd.read_excel(
    #     "/data/xintong/maui/MR_BRAIN_LM/project/preprocess/val_newclass_labels.xlsx")
    # real = lf[classes].values
    lf=pd.read_excel("/data/xintong/maui/MR_BRAIN_LM/project/results/ctclip_chinese_ft/code_data/val_csvd1_labels.xlsx")
    pf = pd.read_excel("/data/xintong/maui/MR_BRAIN_LM/project_cache/results/ctclip_chinese_ft/Validation/probs.xlsx")
    save_path="/data/xintong/maui/MR_BRAIN_LM/project_cache/results/ctclip_chinese_ft/Validation/confusion_matrix.png"
    labels = lf.iloc[:, 1:-1].values.astype(int)
    probs = pf.iloc[:, 1:].values
    AUCs, threshs = cal_auc(probs, labels)
    preds = (probs > threshs).astype(int)
    classes=lf.columns[1:-1].to_list()
    num_classes = len(classes)
    mcm = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(len(labels)):
        r = labels[i]
        p = preds[i]
        xs = np.where(r == 1)
        ys = np.where(p == 1)
        for x in xs[0]:
            mcm[x, ys] += 1
    # print(mcm)
    plt_cm((100*mcm/(mcm.sum(0,keepdims=True)+1e-9)).astype(int), classes, save_path="/data/xintong/maui/MR_BRAIN_LM/project_cache/results/ctclip_chinese_ft/Validation/recall.png")
    plt_cm((100*mcm/(mcm.sum(1,keepdims=True)+1e-9)).astype(int), classes, save_path="/data/xintong/maui/MR_BRAIN_LM/project_cache/results/ctclip_chinese_ft/Validation/precision.png")




def postprocess(pred_file):
    pf = pd.read_excel(pred_file)
    preds = pf.iloc[:, 1:].values.astype(int)
    for i in range(len(tree.level_labels)-1, -1, -1):
        for parent, children in tree.level_labels[i].items():
            children = list(children)
            # 父类=父类和子类中的最大概率
            parent_pred = preds[:, children].max(1)
            preds[:, parent] = np.max((parent_pred, preds[:, parent]), axis=0)

    # 互斥类别：有无异常、肿瘤和其他
    for xs, ys in tree.mutually_exclusive:
        for i in range(preds.shape[0]):
            if (preds[i, xs]).sum() > 0:
                preds[i, ys] = 0

    pf.iloc[:, 1:] = preds
    prob_post_file = pred_file.replace('.xlsx', '_post.xlsx')
    pf.to_excel(prob_post_file, index=False)


def prob2pred(prob_file):
    lf = pd.read_excel(prob_file)
    cols = lf.columns[1:]
    lrr = lf[cols].values
    # ef = pd.read_excel(prob_file.replace('probs', 'eval'))
    # threshs = ef.iloc[1, 1:-1].values.astype(float)
    gf = pd.read_excel(
        "/data/xintong/Projects/LargeModel/train_val_dataset/val_hierclass2_labels.xlsx")
    labels = gf.iloc[:, 1:-1].values.astype(int)
    AUCs, threshs = cal_auc(lrr, labels)
    lrr = (lrr > threshs).astype(int)
    lf[cols] = lrr
    lf.to_excel(prob_file.replace('probs', 'preds'), index=False)


def analyze_each_class(pred_file):
    save_dir = "/data/xintong/Projects/LargeModel/train_val_dataset/fp_fn_cases1"
    os.makedirs(save_dir, exist_ok=True)
    lf = pd.read_excel(pred_file)
    gf = pd.read_excel(
        "/data/xintong/Projects/LargeModel/train_val_dataset/val_hierclass2_labels.xlsx")

    cols = gf.columns[1:-1]

    lrr = lf[cols].values.astype(int)
    grr = gf[cols].values.astype(int)

    fp = (lrr == 1) & (grr == 0)
    fn = (lrr == 0) & (grr == 1)
    fp_fn = fp | fn

    for i, c in enumerate(cols):
        df1 = gf[fp_fn[:, i]][['case', '层级疾病类别']]
        df1.columns = ['case', 'impression']

        df2 = lf[fp_fn[:, i]][lf.columns]

        df = pd.merge(df1, df2, how='inner', on='case')
        df.to_excel(join(save_dir, c+'.xlsx'), index=False)

    num_classes = tree.num_labels
    mcm = np.zeros((num_classes, num_classes), dtype=int)
    for i in range(len(grr)):
        gi = grr[i]
        pi = lrr[i]
        xs = np.where(gi == 1)
        ys = np.where(pi == 1)
        for x in xs[0]:
            mcm[x, ys] += 1
    # print(mcm)
    plt_cm(mcm, cols)


if __name__ == "__main__":
    # multi_label_cm()
    prob2pred(
        "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese_finetune/Validation/probs.xlsx")
    # postprocess(
    #     "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese_finetune/Validation/probs.xlsx")
    analyze_each_class(
        "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese_finetune/Validation/preds.xlsx")
