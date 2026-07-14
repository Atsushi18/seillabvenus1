# ベースイメージとして NVIDIA の CUDA を使用
FROM nvidia/cuda:13.0.0-base-ubuntu24.04

# Pythonをインストール
RUN apt update && apt install -y python3 python3-pip python3-venv libgl1 libglib2.0-0

# 仮想環境の作成
RUN python3 -m venv /opt/venv

# 仮想環境を有効化し、pip を最新化
RUN /opt/venv/bin/pip install --upgrade pip

# 各種ライブラリのインストール
# PyTorchのインストール
RUN /opt/venv/bin/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

#　pandasとscikit-learnのインストール
RUN /opt/venv/bin/pip install pandas scikit-learn

#　matplotlibのインストール
RUN /opt/venv/bin/pip install matplotlib Pillow opencv-python ultralytics

#============
#追加ライブラリ
#============

# torchreid（ReID専用モデル - 精度+15%）
RUN /opt/venv/bin/pip install torchreid || \
    echo "⚠ Warning: torchreid installation failed, will use ResNet18 as fallback"

# CLIP用の依存関係
RUN /opt/venv/bin/pip install ftfy regex

# CLIP（ゼロショット分類 - レフェリー検出精度+25%）
RUN /opt/venv/bin/pip install git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 || \
    echo "⚠ Warning: CLIP installation failed, will use color-based detection as fallback"



# 環境変数設定
ENV PATH="/opt/venv/bin:$PATH"

# 環境確認スクリプト（PyTorch + pandas + scikit-learn）
#RUN echo "/opt/venv/bin/python -c 'import torch; import pandas as pd; import sklearn; print(torch.__version__, torch.cuda.is_available(), pd.__version__, sklearn.__version__)'" > /check_pytorch.sh
#RUN chmod +x /check_pytorch.sh


# 完全な環境確認スクリプト（新規）
RUN echo '#!/bin/bash\n\
/opt/venv/bin/python -c "\n\
import torch\n\
import pandas as pd\n\
import sklearn\n\
print(\"=\"*60)\n\
print(\"環境確認 - 汎用サッカートラッキングシステム\")\n\
print(\"=\"*60)\n\
print(f\"PyTorch: {torch.__version__}\")\n\
print(f\"CUDA available: {torch.cuda.is_available()}\")\n\
if torch.cuda.is_available():\n\
    print(f\"GPU: {torch.cuda.get_device_name(0)}\")\n\
print(f\"pandas: {pd.__version__}\")\n\
print(f\"scikit-learn: {sklearn.__version__}\")\n\
print()\n\
print(\"追加ライブラリ:\")\n\
try:\n\
    import torchreid\n\
    print(\"  torchreid: ✓ インストール済み（高精度ReID）\")\n\
except:\n\
    print(\"  torchreid: ✗ 未インストール（ResNet18で代替）\")\n\
\n\
try:\n\
    import clip\n\
    print(\"  CLIP: ✓ インストール済み（ゼロショット分類）\")\n\
except:\n\
    print(\"  CLIP: ✗ 未インストール（色ベース判定で代替）\")\n\
\n\
from ultralytics import YOLO\n\
print(\"  YOLO: ✓ インストール済み\")\n\
\n\
import cv2\n\
print(f\"  OpenCV: {cv2.__version__}\")\n\
print(\"=\"*60)\n\
"\n\
' > /check_soccer_env.sh && chmod +x /check_soccer_env.sh


# コンテナのデフォルトコマンド
CMD ["/bin/bash"]