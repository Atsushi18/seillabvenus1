"""
========================================
共通ユーティリティ
tracking.py / soccer_tracker.py で共有する処理をまとめたモジュール
========================================
"""

from collections import Counter, deque

import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.cluster import KMeans

# ImageNet の正規化パラメータ
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 描画用の色 (BGR): Team 0 = 赤, Team 1 = 青
TEAM_COLORS = [(0, 0, 255), (255, 0, 0)]
# レフェリー: 黄色
REFEREE_COLOR = (0, 255, 255)


def get_device():
    """利用可能なら CUDA、なければ CPU を返す"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_preprocess(size):
    """ReID 用の前処理パイプラインを構築する"""
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_resnet18_backbone():
    """最後の分類層を除いた学習済み ResNet18 を特徴抽出器として返す"""
    base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    return torch.nn.Sequential(*(list(base_model.children())[:-1]))


def extract_feature(model, preprocess, device, img_bgr):
    """BGR 画像を特徴ベクトル(numpy)に変換する"""
    # OpenCV(BGR) -> PIL(RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    input_batch = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        feature = model(input_batch)

    # 1次元のベクトルに変換して CPU に戻す
    return feature.squeeze().cpu().numpy()


def clip_box(box, width, height):
    """検出ボックスを整数化し、画面内に収まるようにクリップする"""
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    return x1, y1, x2, y2


def crop_box(frame, box, width, height):
    """ボックスをクリップして切り出す。空なら (None, coords) を返す"""
    coords = clip_box(box, width, height)
    x1, y1, x2, y2 = coords
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, coords
    return crop, coords


def build_team_kmeans():
    """チーム分類に使う 2 クラスタの KMeans を構築する"""
    return KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=42)


class BaseTeamClassifier:
    """特徴ベクトルをチームに分類する KMeans ベースの分類器"""

    def __init__(self):
        self.kmeans = build_team_kmeans()
        self.trained = False
        self.team_colors = list(TEAM_COLORS)

    def fit(self, features):
        # float64 に明示的に変換して学習
        self.kmeans.fit(np.asarray(features, dtype=np.float64))
        self.trained = True
        return True

    def predict(self, feature):
        if not self.trained:
            return 0
        return self.kmeans.predict(np.asarray([feature], dtype=np.float64))[0]


class MajorityVoteTracker:
    """トラック ID ごとの過去の判定を保持し、多数決で安定した結果を返す"""

    def __init__(self, maxlen=60):
        self.maxlen = maxlen
        self.history = {}

    def update(self, track_id, value):
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.maxlen)
        self.history[track_id].append(value)
        return Counter(self.history[track_id]).most_common(1)[0][0]


def draw_tracked_box(frame, box, color, text, bg_width=None):
    """検出ボックスとラベルを描画する。

    bg_width が None の場合はラベル文字幅に合わせて背景を描画し、
    数値が指定された場合は固定幅で描画する。
    """
    x1, y1, x2, y2 = box

    # 枠線
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # ラベル背景
    if bg_width is None:
        (text_w, _text_h), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        x_right = x1 + text_w + 10
    else:
        x_right = x1 + bg_width
    cv2.rectangle(frame, (x1, y1 - 25), (x_right, y1), color, -1)

    # 文字
    cv2.putText(
        frame, text, (x1 + 5, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
    )
