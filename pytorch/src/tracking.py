import cv2
import numpy as np
from ultralytics import YOLO
import os

from common import (
    BaseTeamClassifier,
    MajorityVoteTracker,
    build_preprocess,
    build_resnet18_backbone,
    crop_box,
    draw_tracked_box,
    extract_feature,
    get_device,
)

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
        self.device = get_device()
        print(f"ReIDモデルを初期化中... デバイス: {self.device}")

        # ResNet18 (学習済み) を使用
        # 最後の分類層を削除して、特徴量だけを取り出せるように改造
        self.model = build_resnet18_backbone()
        self.model.to(self.device)
        self.model.eval()

        # 画像の前処理 (AIが読める形式に変換)
        self.preprocess = build_preprocess((224, 224))

    def extract(self, img_bgr):
        return extract_feature(self.model, self.preprocess, self.device, img_bgr)

# ==========================================
# 2. チーム分類AI (Clustering) クラス
#    特徴ベクトルを見て、自動でチーム分けする
# ==========================================
class TeamClassifier(BaseTeamClassifier):
    def fit(self, features):
        print(f"-> {len(features)} 人分のデータを学習してチーム分け基準を作成します...")
        return super().fit(features)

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
        return

    # 1. モデルの準備
    print("モデルをロード中...")
    yolo_model = YOLO('yolov8x.pt')  # 物体検出 (最強モデル)
    reid_extractor = ReIDFeatureExtractor() # 特徴抽出
    classifier = TeamClassifier()    # チーム分類

    # 2. 動画の準備
    cap = cv2.VideoCapture(INPUT_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 保存用設定
    os.makedirs("/workspace/output", exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    # 3. 履歴メモリ (多数決用)
    # { ID: [0, 0, 1, 0...] } のように過去の判定を保存
    team_tracker = MajorityVoteTracker(maxlen=60)  # 過去60フレーム分覚える

    # ---------------------------------------------------------
    # Step A: 学習フェーズ (最初の約3秒を見てチームを覚える)
    # ---------------------------------------------------------
    print("\n[Phase 1] 映像の冒頭からチームの特徴を学習します...")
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
                # 画像切り出し
                crop, _ = crop_box(frame, box, width, height)
                if crop is None: continue
                
                # 特徴抽出してリストに追加
                feature = reid_extractor.extract(crop)
                collected_features.append(feature)
        
        current_frame += 1
        if current_frame % 30 == 0:
            print(f"学習進捗: {current_frame}/{frames_for_training} フレーム完了")

    # 集めたデータで学習実行
    if len(collected_features) == 0:
        print("エラー: 人間が検出されませんでした。学習を中止します。")
        return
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
                # 画面外エラー回避 & 画像切り出し
                crop, coords = crop_box(frame, box, width, height)
                if crop is None: continue

                # 1. 特徴抽出
                feature = reid_extractor.extract(crop)
                
                # 2. 単発の予測 (このフレームではどっちに見える？)
                instant_team_id = classifier.predict(feature)

                # 3. 多数決ロジック (履歴を使って安定させる)
                final_team_id = team_tracker.update(track_id, instant_team_id)

                # 4. 描画
                color = classifier.team_colors[final_team_id]
                label = f"Team {final_team_id}"
                draw_tracked_box(
                    frame, coords, color, f"{label} ID:{track_id}", bg_width=120
                )

        # 書き出し
        out.write(frame)

        if frame_count % 50 == 0:
            print(f"処理中: {frame_count}/{total_frames} フレーム完了")

    # 終了処理
    cap.release()
    out.release()
    print("\n========================================")
    print("すべての処理が完了しました！")
    print(f"保存先: {OUTPUT_PATH}")
    print("========================================")

if __name__ == '__main__':
    main()