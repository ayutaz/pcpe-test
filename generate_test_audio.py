"""
テスト用音声ファイル生成スクリプト
簡単な正弦波の音声を生成
"""

import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path


def generate_test_audio(filename="test.wav", duration=3.0, sr=16000):
    """
    テスト用の音声ファイルを生成

    Args:
        filename: 出力ファイル名
        duration: 音声の長さ（秒）
        sr: サンプリングレート
    """
    print(f"テスト音声を生成中: {filename}")

    # 時間軸
    t = np.linspace(0, duration, int(sr * duration))

    # 複数の周波数成分を持つ音声を生成
    # A4 (440Hz) から始まる簡単なメロディ
    frequencies = [
        (0.0, 0.5, 440),    # A4
        (0.5, 1.0, 494),    # B4
        (1.0, 1.5, 523),    # C5
        (1.5, 2.0, 587),    # D5
        (2.0, 2.5, 659),    # E5
        (2.5, 3.0, 698),    # F5
    ]

    audio = np.zeros_like(t)

    for start_time, end_time, freq in frequencies:
        start_idx = int(start_time * sr)
        end_idx = int(end_time * sr)

        # 正弦波生成
        segment = np.sin(2 * np.pi * freq * t[start_idx:end_idx])

        # エンベロープ（フェードイン・フェードアウト）
        fade_len = int(0.05 * sr)  # 50ms
        if len(segment) > 2 * fade_len:
            segment[:fade_len] *= np.linspace(0, 1, fade_len)
            segment[-fade_len:] *= np.linspace(1, 0, fade_len)

        audio[start_idx:end_idx] = segment * 0.5  # 音量調整

    # ビブラートを追加（より現実的な音声に）
    vibrato_freq = 5.0  # 5Hz
    vibrato_depth = 0.02  # 2%
    for start_time, end_time, base_freq in frequencies:
        start_idx = int(start_time * sr)
        end_idx = int(end_time * sr)
        segment_t = t[start_idx:end_idx] - start_time

        # ビブラート効果
        freq_modulation = base_freq * (1 + vibrato_depth * np.sin(2 * np.pi * vibrato_freq * segment_t))
        phase = 2 * np.pi * np.cumsum(freq_modulation) / sr

        audio[start_idx:end_idx] = np.sin(phase) * 0.5

    # 少しのノイズを追加（より現実的に）
    noise = np.random.normal(0, 0.01, len(audio))
    audio += noise

    # クリッピング防止
    audio = np.clip(audio, -1.0, 1.0)

    # 16ビット整数に変換
    audio_int16 = (audio * 32767).astype(np.int16)

    # WAVファイルとして保存
    wavfile.write(filename, sr, audio_int16)

    print(f"テスト音声を生成しました: {filename}")
    print(f"  - 長さ: {duration}秒")
    print(f"  - サンプリングレート: {sr}Hz")
    print(f"  - 周波数範囲: 440Hz - 698Hz")


def generate_speech_like_audio(filename="test_speech.wav", duration=3.0, sr=16000):
    """
    話し声風のテスト音声を生成

    Args:
        filename: 出力ファイル名
        duration: 音声の長さ（秒）
        sr: サンプリングレート
    """
    print(f"話し声風テスト音声を生成中: {filename}")

    t = np.linspace(0, duration, int(sr * duration))
    audio = np.zeros_like(t)

    # 基本周波数の変化パターン（話し声風）
    # 男性の声: 100-150Hz, 女性の声: 200-250Hz
    base_f0 = 120  # 男性の声の基本周波数

    # ピッチの変化を作成（自然な話し声風）
    pitch_contour = base_f0 + 30 * np.sin(2 * np.pi * 0.5 * t)  # ゆっくりとした変化
    pitch_contour += 10 * np.sin(2 * np.pi * 3 * t)  # 速い変化

    # 有声/無声の切り替え（簡単な音節パターン）
    voiced_segments = [
        (0.1, 0.4),
        (0.5, 0.8),
        (0.9, 1.3),
        (1.4, 1.7),
        (1.8, 2.2),
        (2.3, 2.8),
    ]

    for start, end in voiced_segments:
        if end > duration:
            end = duration
        start_idx = int(start * sr)
        end_idx = int(end * sr)

        segment_t = t[start_idx:end_idx]
        segment_pitch = pitch_contour[start_idx:end_idx]

        # 基本周波数とその倍音を生成
        harmonics = [1, 2, 3, 4, 5]  # 基本周波数と倍音
        harmonic_amplitudes = [1.0, 0.5, 0.3, 0.2, 0.1]  # 各倍音の振幅

        segment_audio = np.zeros(len(segment_t))
        for harm, amp in zip(harmonics, harmonic_amplitudes):
            phase = 2 * np.pi * np.cumsum(segment_pitch * harm) / sr
            segment_audio += amp * np.sin(phase)

        # エンベロープ
        fade_len = int(0.02 * sr)  # 20ms
        if len(segment_audio) > 2 * fade_len:
            segment_audio[:fade_len] *= np.linspace(0, 1, fade_len)
            segment_audio[-fade_len:] *= np.linspace(1, 0, fade_len)

        audio[start_idx:end_idx] = segment_audio * 0.3

    # 無声音（摩擦音風ノイズ）を追加
    for i in range(len(voiced_segments) - 1):
        gap_start = voiced_segments[i][1]
        gap_end = voiced_segments[i + 1][0]
        if gap_end - gap_start > 0.05:  # 50ms以上の間隔
            start_idx = int((gap_start + 0.02) * sr)
            end_idx = int((gap_end - 0.02) * sr)
            if end_idx > start_idx:
                noise_segment = np.random.normal(0, 0.05, end_idx - start_idx)
                # 高域通過フィルタ風の効果
                noise_segment = np.diff(np.concatenate([[0], noise_segment]))
                audio[start_idx:end_idx-1] += noise_segment

    # クリッピング防止と正規化
    audio = audio / (np.max(np.abs(audio)) + 1e-6) * 0.8
    audio = np.clip(audio, -1.0, 1.0)

    # 16ビット整数に変換
    audio_int16 = (audio * 32767).astype(np.int16)

    # WAVファイルとして保存
    wavfile.write(filename, sr, audio_int16)

    print(f"話し声風テスト音声を生成しました: {filename}")
    print(f"  - 長さ: {duration}秒")
    print(f"  - サンプリングレート: {sr}Hz")
    print(f"  - 基本周波数範囲: 90Hz - 150Hz")


def main():
    """メイン関数"""
    # 音楽風のテスト音声
    generate_test_audio("test.wav", duration=3.0, sr=16000)

    # 話し声風のテスト音声
    generate_speech_like_audio("test_speech.wav", duration=3.0, sr=16000)

    print("\nテスト音声の生成が完了しました！")
    print("生成されたファイル:")
    print("  - test.wav: 音楽風の音声（メロディ）")
    print("  - test_speech.wav: 話し声風の音声")
    print("\ntest_fcpe_features.py を実行してFCPEの機能をテストできます。")


if __name__ == "__main__":
    main()