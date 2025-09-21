# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

TorchFCPE (Fast Context-based Pitch Estimation) は、音声のピッチ抽出とMIDI変換を行うPyTorchベースのライブラリです。このプロジェクトはtorchfcpeライブラリの使用と開発に関するものです。

## 開発環境

- **パッケージマネージャー**: `uv` を使用（pipの代わり）
- **Python環境**: `.venv` 仮想環境を使用
- **主要依存関係**: torch, torchaudio, librosa, einops, local-attention, numpy

## よく使うコマンド

### パッケージ管理
```bash
# パッケージのインストール
uv pip install torchfcpe

# 依存関係の確認
uv pip show torchfcpe

# 新しいパッケージの追加
uv pip install <package-name>
```

### 開発時のコマンド
```bash
# Python環境の確認
uv python --version

# インストール済みパッケージの一覧
uv pip list
```

## コードアーキテクチャ

### 主要コンポーネント

1. **モデルのロードと推論**
   - `spawn_bundled_infer_model()`: 事前学習済みモデルをロード
   - デバイス設定: 'cpu' または 'cuda'
   - サンプルレート: 通常16000Hz

2. **推論パラメータ**
   - `decoder_mode`: 'local_argmax' が推奨
   - `threshold`: 0.006 (V/UV判定用)
   - `f0_min/f0_max`: 80Hz〜880Hz (ピッチ範囲)
   - `hop_size`: 160 (処理単位)

3. **主要機能**
   - `model.infer()`: ピッチ推論
   - `model.extract_midi()`: MIDI抽出と保存

### torchfcpeライブラリ構造

- `models_infer.py`: 推論用モデルクラス
- `models.py`: モデルアーキテクチャ定義
- `model_conformer_naive.py`: Conformerベースのモデル実装
- `model_convnext.py`: ConvNeXtベースのモデル実装
- `mel_extractor.py`, `mel_fn_librosa.py`: メル特徴量抽出
- `torch_interp.py`: 補間処理
- `tools.py`: ユーティリティ関数
- `assets/`: 事前学習済みモデルファイル

## 重要な注意事項

- **日本語対応**: このプロジェクトでは日本語での返信を行う
- **モデルのコンパイル**: `torch.compile(model)` で高速化可能
- **音声前処理**: librosaを使用してモノラル変換が必要
- **出力長の計算**: `f0_target_length = (audio_length // hop_size) + 1`

## 参考情報

- 論文: "FCPE: A Fast Context-based Pitch Estimation Model" (arXiv:2509.15140)
- DDSP-200Kモデル: 論文で使用されたモデル
- BPM予測: MIDI抽出時に自動予測可能（tempo=Noneの場合）