import torch
import clip
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 加载 CLIP 模型和预训练权重
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# 加载图像并预处理
image_path = "path/to/your/image.jpg"  # 替换为你的图像路径
image = Image.open(image_path)
image_inputs = preprocess(image).unsqueeze(0).to(device)

# 文本输入
text_inputs = clip.tokenize(
    ["a photo of a dog", "a photo of a cat"]).to(device)

# 获取图像和文本嵌入
with torch.no_grad():
    text_latents, image_latents = model(
        image_inputs, text_inputs, return_latents=True)

# 定义 Grad-CAM 函数


def get_grad_cam(model, image_input, target_layer):
    def forward_hook(module, input, output):
        global feature_maps
        feature_maps = output

    def backward_hook(module, grad_input, grad_output):
        global gradients
        gradients = grad_output[0]

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model.encode_image(image_input)
    model.zero_grad()
    output.backward()

    rearrange('b t h w (c pt p1 p2) -> b c (t pt) (h p1) (w p2)',
              p1=patch_height, p2=patch_width, pt=temporal_patch_size)
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
    grad_cam = torch.sum(weights * feature_maps, dim=1).squeeze()

    grad_cam = torch.clamp(grad_cam, min=0).cpu().numpy()
    grad_cam = grad_cam / np.max(grad_cam)  # Normalize to [0, 1]

    return grad_cam


# 获取模型的最后一个卷积层
target_layer = model.visual_transformer.resblocks[-1].mlp.c_fc

# 计算图像的 Grad-CAM
grad_cam_image = get_grad_cam(model, image_latents, target_layer)

# 调整热力图的大小以匹配输入图像
grad_cam_image = np.uint8(255 * grad_cam_image)
heatmap_image = Image.fromarray(grad_cam_image)
heatmap_image = heatmap_image.resize(image.size, resample=Image.BILINEAR)
heatmap_image = np.array(heatmap_image)

# 将热力图叠加到原始图像上
heatmap_image = np.uint8(255 * heatmap_image / heatmap_image.max())
heatmap_image = Image.fromarray(heatmap_image).convert("RGBA")
image = image.convert("RGBA")
overlay_image = Image.blend(image, heatmap_image, alpha=0.5)


# 计算文本的 Grad-CAM
grad_cam_text = get_grad_cam(model, text_inputs, target_layer)

# 调整热力图的大小以匹配输入图像
grad_cam_text = np.uint8(255 * grad_cam_text)
heatmap_text = Image.fromarray(grad_cam_text)
heatmap_text = heatmap_text.resize(image.size, resample=Image.BILINEAR)
heatmap_text = np.array(heatmap_text)

# 将热力图叠加到原始图像上
heatmap_text = np.uint8(255 * heatmap_text / heatmap_text.max())
heatmap_text = Image.fromarray(heatmap_text).convert("RGBA")
text_overlay = Image.blend(image, heatmap_text, alpha=0.5)

# 保存Grad-CAM 结果
text_overlay.save("clip_text_grad_cam.png")
