"""Adapter for the Keras CNN trained from the attached PlantVillage notebook."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3, resnet50


def _canonical_plant_label(folder_name):
    replacements = {
        "Pepper__bell___": "Pepper,_bell___",
        "Tomato__Target_Spot": "Tomato___Target_Spot",
        "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
        "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato_Spider_mites_Two_spotted_spider_mite":
            "Tomato___Spider_mites Two-spotted_spider_mite",
        "Tomato_": "Tomato___",
    }
    for source, target in replacements.items():
        if folder_name.startswith(source):
            return target + folder_name[len(source):]
    return folder_name


class KerasPlantDiseaseClassifier:
    """Expose a Keras image classifier through GreenField's pipeline contract."""

    def __init__(self, model_path):
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("TensorFlow is required for the local plant disease model.") from exc

        self.model_path = Path(model_path)
        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        self.labels = tuple(self._label_from_folder(name) for name in self._dataset_labels())
        output_count = int(self.model.output_shape[-1])
        if len(self.labels) != output_count:
            raise RuntimeError(
                f"Plant disease model outputs {output_count} classes, "
                f"but the dataset labels contain {len(self.labels)}."
            )

    @staticmethod
    def _label_from_folder(folder_name):
        return _canonical_plant_label(folder_name)

    def _dataset_labels(self):
        dataset_path = self.model_path.parent.parent / "datasett" / "PlantVillage"
        if not dataset_path.is_dir():
            raise RuntimeError(f"PlantVillage dataset not found at {dataset_path}")
        return sorted(
            path.name
            for path in dataset_path.iterdir()
            if path.is_dir()
            and any(
                image.is_file()
                and image.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                for image in path.iterdir()
            )
        )

    def __call__(self, image):
        image_array = np.asarray(
            image.convert("RGB").resize((224, 224)), dtype=np.float32
        ) / 255.0
        probabilities = np.asarray(self.model.predict(image_array[None, ...], verbose=0))[0]
        top_indices = np.argsort(probabilities)[::-1][:5]
        return [
            {"label": self.labels[index], "score": float(probabilities[index])}
            for index in top_indices
        ]


class ResNet50PlantDiseaseClassifier:
    """Load the ResNet50 checkpoint exported by the current PlantVillage notebook."""

    def __init__(self, model_path):
        model_path = Path(model_path)
        self.model_path = model_path
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if checkpoint.get("arch") != "ResNet50":
            raise RuntimeError(
                f"Expected a ResNet50 disease checkpoint, got {checkpoint.get('arch')!r}."
            )

        source_labels = checkpoint.get("classes")
        if not isinstance(source_labels, (list, tuple)) or not source_labels:
            raise RuntimeError("The disease checkpoint does not contain its class order.")
        self.labels = tuple(_canonical_plant_label(label) for label in source_labels)
        if len(set(self.labels)) != len(self.labels):
            raise RuntimeError("The disease checkpoint contains duplicate class labels.")

        self.model = resnet50(weights=None)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.fc.in_features, len(self.labels)),
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.model_name = "ResNet50"
        metrics_path = self.model_path.with_name("plant_disease_metrics.json")
        test_accuracy = checkpoint.get("test_accuracy")
        test_examples = checkpoint.get("test_examples")
        if test_accuracy is None and metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics.get("model_name") != self.model_name:
                raise RuntimeError("Plant disease metrics do not match the ResNet50 checkpoint.")
            test_accuracy = metrics.get("test_accuracy")
            test_examples = metrics.get("test_examples")
        if test_accuracy is not None:
            try:
                test_accuracy = float(test_accuracy)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("Plant disease test accuracy must be numeric.") from exc
            if not np.isfinite(test_accuracy) or not 0 <= test_accuracy <= 1:
                raise RuntimeError("Plant disease test accuracy must be between 0 and 1.")
        self.test_accuracy = test_accuracy
        self.test_examples = int(test_examples) if test_examples is not None else None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __call__(self, image):
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        top_indices = torch.argsort(probabilities, descending=True)[:5].tolist()
        return [
            {"label": self.labels[index], "score": float(probabilities[index])}
            for index in top_indices
        ]

    def grad_cam(self, image, class_index):
        """Create a Grad-CAM overlay from the final ResNet residual stage."""
        activations = []

        def capture_activations(_module, _inputs, output):
            activations.append(output)
            output.retain_grad()

        hook = self.model.layer4[-1].register_forward_hook(capture_activations)
        try:
            tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(tensor)
            logits[0, class_index].backward()

            activation = activations[0].detach()[0]
            gradient = activations[0].grad.detach()[0]
            weights = gradient.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=0))
            cam -= cam.min()
            if float(cam.max()) > 0:
                cam /= cam.max()

            heatmap = np.asarray(
                Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8)).resize(
                    image.size, Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            original = np.asarray(image.convert("RGB"), dtype=np.float32)
            heatmap_rgb = np.stack([
                np.full_like(heatmap, 255),
                255 * (1 - heatmap),
                255 * (1 - heatmap),
            ], axis=-1)
            overlay = (0.55 * original + 0.45 * heatmap_rgb).clip(0, 255)
            return Image.fromarray(overlay.astype(np.uint8), mode="RGB")
        finally:
            hook.remove()


class PlantDiseaseNet(nn.Module):
    """Legacy CNN retained to load existing disease-model checkpoints."""

    def __init__(self, class_count):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, class_count),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


class EfficientNetB3PlantDiseaseNet(nn.Module):
    """EfficientNet-B3 classifier used for plant disease recognition."""

    def __init__(self, class_count, pretrained=False):
        super().__init__()
        weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b3(weights=weights)
        input_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(input_features, class_count)

    @property
    def features(self):
        return self.model.features

    def forward(self, inputs):
        return self.model(inputs)


class TorchPlantDiseaseClassifier:
    """Load a local disease checkpoint and expose predictions and Grad-CAM."""

    def __init__(self, model_path):
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.labels = tuple(checkpoint["labels"])
        self.architecture = checkpoint.get("architecture", "legacy")
        self.model_name = (
            "EfficientNet-B3" if self.architecture == "efficientnet_b3" else "Legacy CNN"
        )
        if self.architecture == "efficientnet_b3":
            self.model = EfficientNetB3PlantDiseaseNet(len(self.labels))
        else:
            self.model = PlantDiseaseNet(len(self.labels))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.validation_accuracy = checkpoint.get("validation_accuracy")
        self.macro_f1 = checkpoint.get("macro_f1")
        self.validation_examples = checkpoint.get("validation_examples")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        image_size = 300 if self.architecture == "efficientnet_b3" else 224
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.grad_cam_transform = (
            transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
            if self.architecture == "efficientnet_b3"
            else self.transform
        )

    def __call__(self, image):
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        top_indices = torch.argsort(probabilities, descending=True)[:5].tolist()
        return [
            {"label": self.labels[index], "score": float(probabilities[index])}
            for index in top_indices
        ]

    def grad_cam(self, image, class_index):
        """Create a Grad-CAM overlay for the final convolutional stage."""
        target_layer = (
            self.model.features[-1]
            if self.architecture == "efficientnet_b3"
            else self.model.features[11]
        )
        activations = []

        def capture_activations(_module, _inputs, output):
            activations.append(output)
            output.retain_grad()

        hook = target_layer.register_forward_hook(capture_activations)
        try:
            tensor = self.grad_cam_transform(image.convert("RGB")).unsqueeze(0)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(tensor)
            logits[0, class_index].backward()

            activation = activations[0].detach()[0]
            gradient = activations[0].grad.detach()[0]
            weights = gradient.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * activation).sum(dim=0))
            cam -= cam.min()
            if float(cam.max()) > 0:
                cam /= cam.max()

            heatmap = np.asarray(
                Image.fromarray((cam.cpu().numpy() * 255).astype(np.uint8)).resize(
                    image.size, Image.Resampling.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            original = np.asarray(image.convert("RGB"), dtype=np.float32)
            heatmap_rgb = np.stack([
                np.full_like(heatmap, 255),
                255 * (1 - heatmap),
                255 * (1 - heatmap),
            ], axis=-1)
            overlay = (0.55 * original + 0.45 * heatmap_rgb).clip(0, 255)
            return Image.fromarray(overlay.astype(np.uint8), mode="RGB")
        finally:
            hook.remove()