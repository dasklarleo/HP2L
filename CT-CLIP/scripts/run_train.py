import torch
from transformer_maskgit import CTViT
from transformers import BertTokenizer, BertModel
from ct_clip import CTCLIP, TextTransformer, CTSigLIP
from CTCLIPTrainer import CTClipTrainer, LM_PATH
# from CTCLIP_Cls_Trainer import CTClipTrainer, LM_PATH
from pathlib import Path


tokenizer = BertTokenizer.from_pretrained(LM_PATH, do_lower_case=True)

text_encoder = BertModel.from_pretrained(LM_PATH)

print("---------")
print('Pad_Token_ID:', tokenizer.pad_token_id)
print('Mask_Token_ID:', tokenizer.mask_token_id)
print("-----------")


# image_encoder = CTViT(
#     dim = 512,
#     codebook_size = 8192,
#     image_size=256,
#     patch_size=16,
#     temporal_patch_size=3,
#     spatial_depth = 4,
#     temporal_depth = 4,
#     dim_head = 32,
#     heads=8,
#     channels=4
# )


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
    channels=5
)


# clip = CTCLIP(
#     image_encoder=image_encoder,
#     text_encoder=text_encoder,
#     # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
#     dim_image=2097152,    # 16*16*16*512 (48/3, 256/16)
#     # dim_text=768,
#     dim_text=1024,  # chinese bert
#     dim_latent=512,
#     # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
#     extra_latent_projection=False,
#     use_mlm=False,
#     downsample_image_embeds=False,
#     use_all_token_embeds=False

# )


clip = CTCLIP(
    image_encoder=image_encoder,
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
    # dim_image=196608,    # 6*8*8*512 (48/4, 256/32)
    dim_image=262144,    # 8*8*8*512 (48/6, 256/32)
    # dim_text=768,
    dim_text=1024,  # chinese bert
    dim_latent=512,
    # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
    extra_latent_projection=False,
    use_mlm=False,
    use_visual_ssl=False,
    downsample_image_embeds=False,
    use_all_token_embeds=False)

# clip = CTSigLIP(
#     image_encoder=image_encoder,
#     text_encoder=text_encoder,
#     # dim_image=2097152,    # 16*16*16*512 (240/15, 480/30)
#     dim_image=196608,    # 6*8*8*512 (48/3, 256/32)
#     # dim_text=768,
#     dim_text=1024,  # chinese bert and flag embed
#     dim_latent=512,
#     # whether to use separate projections for text-to-image vs image-to-text comparisons (CLOOB)
#     extra_latent_projection=False,
#     use_mlm=False,
#     downsample_image_embeds=False,
#     use_all_token_embeds=False,
#     text_latent_bias=False)

pkg = torch.load(Path(
    "/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese4/CTClip.best_c5_pair_mix.pt"))
clip.load_state_dict(pkg)

trainer = CTClipTrainer(
    clip,
    reports_file_train="/data/xintong/Projects/LargeModel/train_val_dataset/test_label/train_hierclass2.xlsx",
    reports_file_valid="/data/xintong/Projects/LargeModel/train_val_dataset/test_label/val_hierclass2.xlsx",
    data_train="/data/xintong/maui/MR_BRAIN_LM/project_old/data/",
    data_valid="/data/xintong/maui/MR_BRAIN_LM/project_old/data/",
    labels_file_train="/data/xintong/Projects/LargeModel/train_val_dataset/test_label/train_hierclass2_labels.xlsx",
    labels_file_valid="/data/xintong/Projects/LargeModel/train_val_dataset/test_label/val_hierclass2_labels.xlsx",
    batch_size=2,
    results_folder="/data/xintong/Data/MR_BRAIN_LM/results/ctclip_chinese4/",
    num_train_steps=50001,
    num_workers=8,
    save_results_every=500,
    save_model_every=500,
    lr=2e-6,
    wd=1e-8,
    # accelerate_kwargs={'use_distributed':True}
)

# trainer = CTClipTrainer(
#     clip,
#     reports_file_train="/xintong.wu/Projects/BrainLM/prep/val_reports.csv",
#     reports_file_valid="/xintong.wu/Projects/BrainLM/prep/val_reports.csv",
#     data_train="/xintong.wu/Projects/BrainLM/prep/val_preprocessed/",
#     data_valid="/xintong.wu/Projects/BrainLM/prep/val_preprocessed/",
#     labels="/xintong.wu/Projects/BrainLM/prep/labels.csv",
#     batch_size=2,
#     results_folder="/fulltime/MR_BRAIN_LM/results_cache/ctclip/",
#     num_train_steps=10001,
#     num_workers=6,
# )

# trainer = CTClipTrainer(
#     clip,
#     reports_file_train="/xintong.wu/Projects/BrainLM/preprocess/train.xlsx",
#     reports_file_valid="/xintong.wu/Projects/BrainLM/preprocess/val.xlsx",
#     data_train="/Project/MR_BRAIN_LM/project/data/",
#     data_valid="/Project/MR_BRAIN_LM/project/data/",
#     labels="/xintong.wu/Projects/BrainLM/preprocess/labels.xlsx",
#     batch_size=4,
#     results_folder="/fulltime/MR_BRAIN_LM/results_cache/ctclip/",
#     num_train_steps=100001,
#     num_workers=6,
# )

# with open('/data/log.txt', 'a+') as f:
#     f.write('start\n')
# with open('/data/log.txt', 'a+') as f:
#     f.write('start2\n')

trainer.train()
