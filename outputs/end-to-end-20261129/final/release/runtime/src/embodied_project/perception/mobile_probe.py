"""A frozen MobileNetV2 feature pyramid and a three-class linear segmentation head."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

BACKBONE_URL = "https://huggingface.co/onnxmodelzoo/mobilenetv2-7/resolve/main/mobilenetv2-7.onnx"
BACKBONE_SHA256 = "c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f"
LAYERS = tuple("onnx_node!mobilenetv20_features_linearbottleneck" + name for name in
               ("0_batchnorm2_fwd", "2_elemwise_add0", "5_elemwise_add0"))


def fetch_backbone(path):
    """Fetch on explicit training setup and verify the exact Model Zoo release."""
    from shutil import copyfileobj
    from urllib.request import urlopen
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with TemporaryDirectory(dir=path.parent) as work:
            temp = Path(work) / "net.onnx"
            with urlopen(BACKBONE_URL, timeout=45) as response, temp.open("wb") as stream:
                copyfileobj(response, stream)
            if sha256(temp.read_bytes()).hexdigest() != BACKBONE_SHA256:
                raise ValueError("Unexpected MobileNetV2 weights")
            temp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != BACKBONE_SHA256:
        raise ValueError("Unexpected MobileNetV2 weights")
    return path


class FrozenProbe:
    def __init__(self, backbone):
        self.net = cv2.dnn.readNetFromONNX(str(backbone))

    def features(self, rgb):
        small = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
        small -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        small /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.net.setInput(np.ascontiguousarray(small.transpose(2, 0, 1)[None]))
        return np.concatenate([cv2.resize(f[0].transpose(1, 2, 0), (112, 112)) for f in self.net.forward(LAYERS)], axis=2)

    def fit(self, examples, rng):
        samples, labels = [], []
        for image, targets in examples:
            feature = self.features(image)
            ids = cv2.resize(targets, (112, 112), interpolation=cv2.INTER_NEAREST)
            for label, limit in enumerate((450, 120, 120)):
                group = feature[ids == label]
                selected = rng.choice(len(group), min(len(group), limit), replace=False)
                samples.append(group[selected])
                labels.extend([label] * len(selected))
        x, y = np.vstack(samples).astype(np.float64), np.asarray(labels)
        self.mean, self.scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.001)
        x = (x - self.mean) / self.scale
        x = np.column_stack((x, np.ones(len(x))))
        target = np.eye(3)[y]
        self.head = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 10., x.T @ target)
        self.head, self.mean, self.scale = [v.astype(np.float32) for v in (self.head, self.mean, self.scale)]

    def labels(self, image):
        feature = (self.features(image) - self.mean) / self.scale
        score = feature @ self.head[:-1] + self.head[-1]
        score = cv2.resize(score, (image.shape[1], image.shape[0]))
        return score.argmax(axis=2).astype(np.uint8)

    def __call__(self, image, color):
        return (self.labels(image) == {"red": 1, "green": 2}[color]).astype(np.uint8)

    def save(self, path):
        np.savez_compressed(path, head=self.head, mean=self.mean, scale=self.scale, backbone_sha256=BACKBONE_SHA256)

    @classmethod
    def load(cls, backbone, path):
        if sha256(Path(backbone).read_bytes()).hexdigest() != BACKBONE_SHA256:
            raise ValueError("Unexpected MobileNetV2 weights")
        probe = cls(backbone)
        with np.load(path, allow_pickle=False) as data:
            if str(data["backbone_sha256"]) != BACKBONE_SHA256:
                raise ValueError("Vision head and backbone differ")
            probe.head, probe.mean, probe.scale = data["head"], data["mean"], data["scale"]
        return probe
