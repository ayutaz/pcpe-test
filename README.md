# FCPE実験プロジェクト

TorchFCPE（Fast Context-based Pitch Estimation）の機能テストと実験を行うプロジェクト。

## セットアップ

```bash
# uvのインストール（まだの場合）
# Mac/Linux:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows:
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 依存関係のインストール
uv pip install -r requirements.txt
```

## 使い方

```bash
# FCPEの全機能テスト（音声ファイル必要）
uv run test_fcpe_features.py

# テスト用音声生成（オプション）
uv run generate_test_audio.py
```

## ファイル構成

- `test_fcpe_features.py` - FCPEの6つのコア機能をテスト
- `generate_test_audio.py` - テスト用音声ファイル生成
- `test.wav` - テスト用音声ファイル（gitignore対象）
- `requirements.txt` - 必要なパッケージ一覧

## 出力

- `fcpe_experiments_results.png` - 実験結果のグラフ