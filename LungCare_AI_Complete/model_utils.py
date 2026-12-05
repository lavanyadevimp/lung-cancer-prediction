
import os
import json
import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
import base64

from PIL import Image
from io import BytesIO
from torchvision import transforms

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

with open(
    os.path.join(MODEL_DIR, "hybrid_config.json")
) as f:

    config = json.load(f)

vit_config = config["vit_config"]
dnn_config = config["dnn_config"]

CLASSES = config["classes"]
IMAGE_SIZE = vit_config["image_size"]


class LungCancerDNN(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden1,
        hidden2,
        dropout,
        num_classes
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden2, num_classes)
        )

    def forward(self, x):

        return self.network(x)


class HybridViTDNN(nn.Module):

    def __init__(self, vit, dnn):

        super().__init__()

        self.vit = vit
        self.dnn = dnn

    def forward(self, x):

        features = self.vit(x)

        return self.dnn(features)


def load_model():

    vit = timm.create_model(
        vit_config["model_name"],
        pretrained=False,
        num_classes=0
    )

    for block in vit.blocks:

        block.attn.fused_attn = False

    dnn = LungCancerDNN(
        input_dim=dnn_config["input_dim"],
        hidden1=dnn_config["hidden1"],
        hidden2=dnn_config["hidden2"],
        dropout=dnn_config["dropout"],
        num_classes=dnn_config["num_classes"]
    )

    model = HybridViTDNN(
        vit, dnn
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            os.path.join(
                MODEL_DIR,
                "hybrid_vit_dnn_gwo.pth"
            ),
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    model.requires_grad_(False)

    return model


model = load_model()

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BICUBIC
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        vit_config["mean"],
        vit_config["std"]
    )
])


def encode_image(image):

    buffer = BytesIO()

    Image.fromarray(image).save(
        buffer, format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


def predict_and_explain(image):

    image = image.convert("RGB")

    input_tensor = transform(image)

    input_tensor = (
        input_tensor.unsqueeze(0)
        .to(DEVICE)
        .requires_grad_(True)
    )

    attention_maps = []
    hooks = []

    def attention_hook(module, inputs, output):

        attention_maps.append(output)

    for block in model.vit.blocks:

        hook = block.attn.attn_drop.register_forward_hook(
            attention_hook
        )

        hooks.append(hook)

    try:

        with torch.enable_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs, dim=1
            )

            predicted_index = int(
                outputs.argmax(dim=1).item()
            )

            gradients = torch.autograd.grad(
                outputs[0, predicted_index],
                attention_maps
            )

        num_tokens = attention_maps[0].shape[-1]

        result = torch.eye(num_tokens)

        for attention, gradient in zip(
            attention_maps, gradients
        ):

            weighted_attention = (
                attention * gradient
            ).mean(dim=1)[0]

            weighted_attention = (
                weighted_attention.clamp(min=0)
                .detach().cpu()
            )

            weighted_attention += torch.eye(
                num_tokens
            )

            weighted_attention /= (
                weighted_attention.sum(
                    dim=-1,
                    keepdim=True
                ).clamp_min(1e-8)
            )

            result = weighted_attention @ result

        mask = result[0, 1:]

        grid_size = int(
            np.sqrt(mask.numel())
        )

        mask = mask.reshape(
            grid_size, grid_size
        ).numpy()

        mask -= mask.min()

        mask /= mask.max() + 1e-8

    finally:

        for hook in hooks:

            hook.remove()

    original = np.array(
        image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BICUBIC
        )
    )

    resized_mask = cv2.resize(
        mask,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    resized_mask = np.clip(
        resized_mask, 0, 1
    )

    heatmap = cv2.applyColorMap(
        np.uint8(255 * resized_mask),
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original, 0.6,
        heatmap, 0.4,
        0
    )

    scores = (
        probabilities[0]
        .detach().cpu().numpy()
    )

    return {

        "prediction": CLASSES[predicted_index],

        "confidence": round(
            float(scores[predicted_index] * 100),
            2
        ),

        "probabilities": [

            {
                "label": label,
                "score": round(float(score * 100), 2)
            }

            for label, score in zip(
                CLASSES, scores
            )
        ],

        "original": encode_image(original),

        "heatmap": encode_image(heatmap),

        "overlay": encode_image(overlay)
    }
