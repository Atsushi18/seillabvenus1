import torch
from ultralytics import YOLO
import cv2

def main():
    print("----- 環境チェック開始 -----")
    
    # 1. GPUチェック
    if torch.cuda.is_available():
        print(f"✅ GPU (CUDA) が使えます: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ GPUが認識されていません。CPUで動作します。")

    # 2. YOLOの動作チェック
    # 初回はモデル(yolov8n.pt)を自動でダウンロードします
    try:
        print("\nモデルを読み込んでいます...")
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8モデルの読み込みに成功しました！")
    except Exception as e:
        print(f"❌ モデル読み込みエラー: {e}")
        return

    print("\n----- 準備完了！研究を開始できます -----")

if __name__ == "__main__":
    main()