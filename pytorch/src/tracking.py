import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from ultralytics import YOLO
from sklearn.cluster import KMeans
from PIL import Image
from collections import deque, Counter
import os
import sys

# ==========================================
# ★設定エリア: ここだけ変更すれば動きます
# ==========================================
# 入力動画のファイル名 (dateフォルダの中にあるファイル名に合わせてください)
INPUT_FILENAME = "soccer.mp4" 

# ディレクトリ設定 (Docker内のパス)
INPUT_PATH = f"/workspace/date/{INPUT_FILENAME}"
OUTPUT_PATH = "/workspace/output/result_tracking.mp4"

# ==========================================
# 1. 特徴抽出AI (ReID) クラス
#    画像の見た目を512個の数字(ベクトル)に変換する
# ==========================================
class ReIDFeatureExtractor:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._extract_error_logged = False
        print(f"ReIDモデルを初期化中... デバイス: {self.device}")

        # ResNet18 (学習済み) を使用
        # 最後の分類層を削除して、特徴量だけを取り出せるように改造
        base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model = torch.nn.Sequential(*(list(base_model.children())[:-1]))
        
        self.model.to(self.device)
        self.model.eval()

        # 画像の前処理 (AIが読める形式に変換)
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract(self, img_bgr):
        if img_bgr is None or img_bgr.size == 0:
            return None

        try:
            # OpenCV(BGR) -> PIL(RGB)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            input_tensor = self.preprocess(pil_img)
            input_batch = input_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                feature = self.model(input_batch)

            # 1次元のベクトルに変換してCPUに戻す
            return feature.squeeze().cpu().numpy()
        except Exception as e:
            if not self._extract_error_logged:
                print(f"警告: 特徴抽出に失敗しました（以降の同種エラーは抑制されます）: {e}")
                self._extract_error_logged = True
            return None

# ==========================================
# 2. チーム分類AI (Clustering) クラス
#    特徴ベクトルを見て、自動でチーム分けする
# ==========================================
class TeamClassifier:
    def __init__(self):
        # 2チームに分ける (K-Means法)
        self.kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=42)
        self.trained = False
        # 描画用の色: 0=赤, 1=青
        self.team_colors = [(0, 0, 255), (255, 0, 0)]

    def fit(self, features):
        print(f"-> {len(features)} 人分のデータを学習してチーム分け基準を作成します...")
        self.kmeans.fit(features)
        self.trained = True

    def predict(self, feature):
        if not self.trained: return 0
        return self.kmeans.predict([feature])[0]

# ==========================================
# メイン処理
# ==========================================
def main():
    print(f"----- システム起動 -----")
    print(f"入力: {INPUT_PATH}")
    print(f"出力: {OUTPUT_PATH}")

    # ファイルの存在確認
    if not os.path.exists(INPUT_PATH):
        print(f"エラー: 入力ファイルが見つかりません -> {INPUT_PATH}")
        print("フォルダ名 'date' やファイル名が正しいか確認してください。")
        sys.exit(1)

    # 1. モデルの準備
    print("モデルをロード中...")
    try:
        yolo_model = YOLO('yolov8x.pt')  # 物体検出 (最強モデル)
    except Exception as e:
        print(f"エラー: YOLOモデルのロードに失敗しました: {e}")
        sys.exit(1)
    reid_extractor = ReIDFeatureExtractor() # 特徴抽出
    classifier = TeamClassifier()    # チーム分類

    # 2. 動画の準備
    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"エラー: 動画ファイルを開けません -> {INPUT_PATH}")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if width == 0 or height == 0 or fps == 0:
        print(f"エラー: 動画のメタデータを取得できませんでした (幅={width}, 高さ={height}, FPS={fps})")
        cap.release()
        sys.exit(1)

    # 保存用設定
    os.makedirs("/workspace/output", exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not out.isOpened():
        print(f"エラー: 出力ファイルを開けません -> {OUTPUT_PATH}")
        cap.release()
        sys.exit(1)

    # 3. 履歴メモリ (多数決用)
    # { ID: [0, 0, 1, 0...] } のように過去の判定を保存
    team_history = {}

    # ---------------------------------------------------------
    # Step A: 学習フェーズ (最初の約3秒を見てチームを覚える)
    # ---------------------------------------------------------
    print("\n[Phase 1] 映像の冒頭からチームの特徴を学習します...")

    # cap / out は例外発生時でも必ず解放する
    try:
        collected_features = []
        frames_for_training = 90 # 3秒分 (30fps換算)
        
        current_frame = 0
        while current_frame < frames_for_training:
            success, frame = cap.read()
            if not success: break
            
            # YOLOで人を検出
            results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)
            
            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box)
                    # 画像切り出し
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0: continue
                    
                    # 特徴抽出してリストに追加
                    feature = reid_extractor.extract(crop)
                    if feature is not None:
                        collected_features.append(feature)
            
            current_frame += 1
            if current_frame % 30 == 0:
                print(f"学習進捗: {current_frame}/{frames_for_training} フレーム完了")

        # 集めたデータで学習実行
        if len(collected_features) == 0:
            print("エラー: 人間が検出されませんでした。学習を中止します。")
            sys.exit(1)
        classifier.fit(np.array(collected_features))
        print("学習完了！この試合のチームカラーを理解しました。")

        # ---------------------------------------------------------
        # Step B: 推論フェーズ (最初から再生して書き込み)
        # ---------------------------------------------------------
        print("\n[Phase 2] 本番処理を開始します (映像解析 & 書き出し)...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # 巻き戻し
        frame_count = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success: break
            frame_count += 1

            # YOLOでトラッキング
            results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().numpy()

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # 画面外エラー回避
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0: continue

                    # 1. 特徴抽出
                    feature = reid_extractor.extract(crop)
                    if feature is None:
                        continue
                    
                    # 2. 単発の予測 (このフレームではどっちに見える？)
                    instant_team_id = classifier.predict(feature)

                    # 3. 多数決ロジック (履歴を使って安定させる)
                    if track_id not in team_history:
                        team_history[track_id] = deque(maxlen=60) # 過去60フレーム分覚える
                    
                    team_history[track_id].append(instant_team_id)
                    
                    # 履歴の中で一番多いチームIDを採用
                    final_team_id = Counter(team_history[track_id]).most_common(1)[0][0]

                    # 4. 描画
                    color = classifier.team_colors[final_team_id]
                    label = f"Team {final_team_id}"

                    # 枠線
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    # ラベル背景
                    cv2.rectangle(frame, (x1, y1-25), (x1+120, y1), color, -1)
                    # 文字
                    cv2.putText(frame, f"{label} ID:{track_id}", (x1+5, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # 書き出し
            out.write(frame)

            if frame_count % 50 == 0:
                print(f"処理中: {frame_count}/{total_frames} フレーム完了")
    finally:
        # 終了処理
        cap.release()
        out.release()

    print("\n========================================")
    print("すべての処理が完了しました！")
    print(f"保存先: {OUTPUT_PATH}")
    print("========================================")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n中断されました。")
        sys.exit(130)
    except Exception as e:
        print(f"\n予期しないエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)