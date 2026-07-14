"""
========================================
汎用サッカートラッキングシステム v2.0 (修正版)
========================================
"""

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO
from sklearn.cluster import KMeans
from PIL import Image
from collections import deque, Counter
import os
import sys

# ==========================================
# ★パス設定
# ==========================================
INPUT_PATH = "/workspace/date/short.mp4"
OUTPUT_DIR = "/workspace/output"

# 出力ファイル名（入力ファイル名に _tracked を追加）
INPUT_FILENAME = os.path.basename(INPUT_PATH)
OUTPUT_FILENAME = INPUT_FILENAME.replace('.mp4', '_tracked.mp4')
OUTPUT_PATH = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

# パラメータ（必要に応じて変更）
REFEREE_CONFIDENCE_THRESHOLD = float(os.getenv('REFEREE_THRESHOLD', '0.65'))
TRAINING_FRAMES = int(os.getenv('TRAINING_FRAMES', '90'))

# ==========================================
# 1. OSNet特徴抽出器
# ==========================================
class OSNetFeatureExtractor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._extract_error_logged = False
        print(f"[INFO] OSNetモデルを初期化中... デバイス: {self.device}")
        
        if not torch.cuda.is_available():
            print("[WARNING] CUDAが利用できません。CPUモードで実行します（処理が遅くなります）")
        
        try:
            import torchreid
            self.model = torchreid.models.build_model(
                name='osnet_x1_0',
                num_classes=1000,
                pretrained=True
            )
            self.model.to(self.device)
            self.model.eval()
            print("[SUCCESS] OSNetモデルのロード完了（高精度ReIDモデル）")
            self.use_osnet = True
        except ImportError:
            print("[WARNING] torchreidが見つかりません。ResNet18にフォールバック...")
            print("          より高精度にするには: pip install torchreid")
            import torchvision.models as models
            base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.model = torch.nn.Sequential(*(list(base_model.children())[:-1]))
            self.model.to(self.device)
            self.model.eval()
            self.use_osnet = False
        except Exception as e:
            print(f"[ERROR] モデルの初期化に失敗: {e}")
            sys.exit(1)
        
        self.preprocess = transforms.Compose([
            transforms.Resize((256, 128) if self.use_osnet else (224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])
    
    def extract(self, img_bgr):
        if img_bgr.size == 0:
            return None
        
        try:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            input_tensor = self.preprocess(pil_img)
            input_batch = input_tensor.unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                feature = self.model(input_batch)
            
            return feature.squeeze().cpu().numpy()
        except Exception as e:
            if not self._extract_error_logged:
                print(f"[WARNING] 特徴抽出に失敗しました（以降の同種エラーは抑制されます）: {e}")
                self._extract_error_logged = True
            return None

# ==========================================
# 2. CLIP レフェリー検出器
# ==========================================
class CLIPRefereeDetector:
    def __init__(self, threshold=0.65):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold
        self._clip_error_logged = False
        
        try:
            import clip
            print("[INFO] CLIPモデルを初期化中...")
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            
            self.text_prompts = [
                "a soccer player wearing team uniform",
                "a soccer referee in black uniform",
                "a soccer referee in yellow uniform",
                "a soccer referee in bright colored uniform"
            ]
            self.text_tokens = clip.tokenize(self.text_prompts).to(self.device)
            
            print("[SUCCESS] CLIPモデルのロード完了（ゼロショット分類）")
            self.use_clip = True
        except ImportError:
            print("[WARNING] CLIPが見つかりません。色ベース判定にフォールバック...")
            print("          より高精度にするには: pip install git+https://github.com/openai/CLIP.git")
            self.use_clip = False
        except Exception as e:
            print(f"[WARNING] CLIPの初期化に失敗: {e}")
            print("          色ベース判定にフォールバック...")
            self.use_clip = False
    
    def is_referee(self, img_bgr):
        if not self.use_clip:
            return self._color_based_detection(img_bgr)
        
        try:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            
            image = self.preprocess(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.model.encode_image(image)
                text_features = self.model.encode_text(self.text_tokens)
                
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                probs = similarity[0].cpu().numpy()
            
            player_prob = probs[0]
            referee_prob = probs[1:].sum()
            
            return referee_prob > self.threshold
        
        except Exception as e:
            if not self._clip_error_logged:
                print(f"[WARNING] CLIP判定に失敗しました。色ベース判定にフォールバックします（以降の同種エラーは抑制されます）: {e}")
                self._clip_error_logged = True
            return self._color_based_detection(img_bgr)
    
    def _color_based_detection(self, img_bgr):
        avg_color = img_bgr.mean(axis=(0, 1))
        b, g, r = avg_color
        
        is_black = (r < 60 and g < 60 and b < 60)
        is_yellow = (r > 150 and g > 150 and b < 120)
        is_bright = (g > 200 or r > 220)
        
        return is_black or is_yellow or is_bright

# ==========================================
# 3. チーム分類器（修正版）
# ==========================================
class DynamicTeamClassifier:
    def __init__(self):
        self.kmeans = KMeans(
            n_clusters=2,
            init='k-means++',
            n_init=10,
            random_state=42
        )
        self.trained = False
        
        self.team_colors = [
            (0, 0, 255),    # Team 0: 赤
            (255, 0, 0)     # Team 1: 青
        ]
        self.referee_color = (0, 255, 255)  # レフェリー: 黄色
    
    def fit(self, features):
        """選手の特徴からチーム分類基準を学習"""
        if len(features) < 10:
            print(f"[ERROR] 特徴数が少なすぎます（{len(features)}個）。最低10個必要です。")
            return False
        
        print(f"[INFO] {len(features)}人分のデータから2チーム分類基準を作成...")
        # 🔧 修正: float64に明示的に変換
        self.kmeans.fit(np.array(features, dtype=np.float64))
        self.trained = True
        return True
    
    def predict(self, feature):
        """特徴ベクトルからチームIDを予測"""
        if not self.trained:
            return 0
        # 🔧 修正: float64に明示的に変換
        return self.kmeans.predict(np.array([feature], dtype=np.float64))[0]

# ==========================================
# 4. メイン処理
# ==========================================
def main():
    print("=" * 60)
    print("汎用サッカートラッキングシステム v2.0")
    print("=" * 60)
    print(f"[CONFIG] 入力: {INPUT_PATH}")
    print(f"[CONFIG] 出力: {OUTPUT_PATH}")
    print(f"[CONFIG] レフェリー閾値: {REFEREE_CONFIDENCE_THRESHOLD}")
    print(f"[CONFIG] 学習フレーム数: {TRAINING_FRAMES}")
    print()
    
    # ファイル確認
    if not os.path.exists(INPUT_PATH):
        print(f"[ERROR] 入力ファイルが見つかりません: {INPUT_PATH}")
        print("[HINT] ファイルパスを確認してください")
        sys.exit(1)
    
    # 出力ディレクトリの確認・作成
    if not os.path.exists(OUTPUT_DIR):
        print(f"[INFO] 出力ディレクトリを作成します: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # モデルの準備
    print("[1/5] モデルの初期化中...")
    try:
        yolo_model = YOLO('yolov8x.pt')
    except Exception as e:
        print(f"[ERROR] YOLOモデルのロードに失敗: {e}")
        sys.exit(1)
    
    reid_extractor = OSNetFeatureExtractor()
    referee_detector = CLIPRefereeDetector(threshold=REFEREE_CONFIDENCE_THRESHOLD)
    team_classifier = DynamicTeamClassifier()
    
    # 動画の準備
    print("\n[2/5] 動画ファイルを開いています...")
    cap = cv2.VideoCapture(INPUT_PATH)
    
    if not cap.isOpened():
        print(f"[ERROR] 動画ファイルを開けません: {INPUT_PATH}")
        sys.exit(1)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"[INFO] 解像度: {width}x{height}")
    print(f"[INFO] FPS: {fps}")
    print(f"[INFO] 総フレーム数: {total_frames}")
    
    # 出力設定
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"[ERROR] 出力ファイルを開けません: {OUTPUT_PATH}")
        sys.exit(1)
    
    team_history = {}
    
    # cap / out は例外発生時でも必ず解放する
    try:
        # Phase 1: 学習フェーズ
        print(f"\n[3/5] 学習フェーズ（最初の{TRAINING_FRAMES}フレームを解析）...")
        player_features = []
        referee_count = 0
        player_count = 0
        
        frame_idx = 0
        while frame_idx < TRAINING_FRAMES:
            success, frame = cap.read()
            if not success:
                break
            
            results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    
                    if referee_detector.is_referee(crop):
                        referee_count += 1
                        continue
                    
                    feature = reid_extractor.extract(crop)
                    if feature is not None:
                        player_features.append(feature)
                        player_count += 1
            
            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"[PROGRESS] {frame_idx}/{TRAINING_FRAMES} | 選手: {player_count} | レフェリー: {referee_count}")
        
        if len(player_features) < 10:
            print(f"\n[ERROR] 選手データが不足しています（{len(player_features)}個）")
            print("[HINT] TRAINING_FRAMES を増やしてください")
            sys.exit(1)
        
        print(f"\n[INFO] 収集完了: 選手 {player_count}人、レフェリー {referee_count}人")
        
        if not team_classifier.fit(np.array(player_features)):
            sys.exit(1)
        
        print("[SUCCESS] チーム分類基準の学習完了！")
        
        # Phase 2: 推論フェーズ
        print(f"\n[4/5] 推論フェーズ（全{total_frames}フレームを処理）...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        frame_count = 0
        team_stats = {0: 0, 1: 0, 'referee': 0}
        
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame_count += 1
            
            results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()
                
                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    
                    is_ref = referee_detector.is_referee(crop)
                    
                    if is_ref:
                        label = "Referee"
                        color = team_classifier.referee_color
                        team_stats['referee'] += 1
                    else:
                        feature = reid_extractor.extract(crop)
                        if feature is None:
                            continue
                        
                        instant_team = team_classifier.predict(feature)
                        
                        if track_id not in team_history:
                            team_history[track_id] = deque(maxlen=60)
                        
                        team_history[track_id].append(instant_team)
                        final_team = Counter(team_history[track_id]).most_common(1)[0][0]
                        
                        label = f"Team {final_team}"
                        color = team_classifier.team_colors[final_team]
                        team_stats[final_team] += 1
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    label_text = f"{label} ID:{track_id}"
                    (text_w, text_h), _ = cv2.getTextSize(
                        label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                    )
                    cv2.rectangle(frame, (x1, y1-25), (x1+text_w+10, y1), color, -1)
                    cv2.putText(
                        frame, label_text, (x1+5, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )
            
            out.write(frame)
            
            if frame_count % 100 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"[PROGRESS] {frame_count}/{total_frames} ({progress:.1f}%)")
        
        # 終了処理
        print("\n[5/5] 処理完了、ファイルを保存中...")
    finally:
        cap.release()
        out.release()
    
    print("\n" + "=" * 60)
    print("処理完了！")
    print("=" * 60)
    print(f"[OUTPUT] {OUTPUT_PATH}")
    print(f"\n[STATS] 検出統計:")
    print(f"  Team 0 (赤): {team_stats[0]} 人フレーム")
    print(f"  Team 1 (青): {team_stats[1]} 人フレーム")
    print(f"  Referee (黄): {team_stats['referee']} 人フレーム")
    print("=" * 60)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] ユーザーによって中断されました")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] 予期しないエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)