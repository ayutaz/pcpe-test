"""
FCPEコア機能テストスクリプト
Python 3.12対応
"""

import torch
import numpy as np
import librosa
import matplotlib.pyplot as plt
from torchfcpe import spawn_bundled_infer_model
from pathlib import Path
import time
from typing import Optional, Tuple, Dict, Any


class FCPEExperiments:
    """FCPEの各種実験を行うクラス"""

    def __init__(self, audio_path: str, device: str = 'cpu'):
        """
        初期化

        Args:
            audio_path: テスト用音声ファイルのパス
            device: 'cpu' または 'cuda'
        """
        self.audio_path = audio_path
        self.device = device
        self.sr = 16000
        self.hop_size = 160

        # 音声ファイルの読み込み
        self.audio, _ = librosa.load(audio_path, sr=self.sr)
        self.audio = librosa.to_mono(self.audio)
        self.audio_length = len(self.audio)
        self.f0_target_length = (self.audio_length // self.hop_size) + 1

        # テンソルに変換
        self.audio_tensor = torch.from_numpy(self.audio).float().unsqueeze(0).unsqueeze(-1).to(device)

        # モデルのロード
        print(f"モデルをロード中... (device: {device})")
        self.model = spawn_bundled_infer_model(device=device)
        print("モデルのロード完了")

        # 結果を保存する辞書
        self.results = {}

    def experiment_1_basic_pitch_estimation(self) -> np.ndarray:
        """
        実験1: 基本的なピッチ推定機能
        """
        print("\n" + "="*50)
        print("実験1: 基本的なピッチ推定")
        print("="*50)

        start_time = time.time()
        f0 = self.model.infer(
            self.audio_tensor,
            sr=self.sr,
            decoder_mode='local_argmax',
            threshold=0.006,
            f0_min=80,
            f0_max=880,
            interp_uv=False,
            output_interp_target_length=self.f0_target_length,
        )
        elapsed_time = time.time() - start_time

        f0_numpy = f0.squeeze().cpu().numpy()

        print(f"推定完了: {elapsed_time:.3f}秒")
        print(f"出力形状: {f0_numpy.shape}")
        print(f"平均ピッチ: {np.nanmean(f0_numpy[f0_numpy > 0]):.2f} Hz")
        print(f"最小ピッチ: {np.nanmin(f0_numpy[f0_numpy > 0]):.2f} Hz")
        print(f"最大ピッチ: {np.nanmax(f0_numpy[f0_numpy > 0]):.2f} Hz")

        self.results['basic'] = f0_numpy
        return f0_numpy

    def experiment_2_decoder_comparison(self) -> Dict[str, np.ndarray]:
        """
        実験2: デコーダーモードの比較（argmax vs local_argmax）
        """
        print("\n" + "="*50)
        print("実験2: デコーダーモードの比較")
        print("="*50)

        results = {}

        for decoder_mode in ['argmax', 'local_argmax']:
            print(f"\nデコーダーモード: {decoder_mode}")
            start_time = time.time()

            f0 = self.model.infer(
                self.audio_tensor,
                sr=self.sr,
                decoder_mode=decoder_mode,
                threshold=0.006,
                interp_uv=False,
                output_interp_target_length=self.f0_target_length,
            )
            elapsed_time = time.time() - start_time

            f0_numpy = f0.squeeze().cpu().numpy()
            results[decoder_mode] = f0_numpy

            print(f"  処理時間: {elapsed_time:.3f}秒")
            print(f"  平均ピッチ: {np.nanmean(f0_numpy[f0_numpy > 0]):.2f} Hz")

        # 差分の計算
        diff = np.abs(results['argmax'] - results['local_argmax'])
        print(f"\n平均差分: {np.mean(diff):.2f} Hz")
        print(f"最大差分: {np.max(diff):.2f} Hz")

        self.results['decoder_comparison'] = results
        return results

    def experiment_3_threshold_impact(self) -> Dict[float, np.ndarray]:
        """
        実験3: 閾値パラメータの影響を確認
        """
        print("\n" + "="*50)
        print("実験3: 閾値パラメータの影響")
        print("="*50)

        thresholds = [0.003, 0.006, 0.01, 0.02]
        results = {}

        for threshold in thresholds:
            print(f"\n閾値: {threshold}")

            f0 = self.model.infer(
                self.audio_tensor,
                sr=self.sr,
                decoder_mode='local_argmax',
                threshold=threshold,
                interp_uv=False,
                output_interp_target_length=self.f0_target_length,
            )

            f0_numpy = f0.squeeze().cpu().numpy()
            results[threshold] = f0_numpy

            voiced_frames = np.sum(f0_numpy > 0)
            total_frames = len(f0_numpy)
            voiced_ratio = voiced_frames / total_frames * 100

            print(f"  有声フレーム数: {voiced_frames}/{total_frames} ({voiced_ratio:.1f}%)")
            print(f"  平均ピッチ（有声部のみ）: {np.nanmean(f0_numpy[f0_numpy > 0]):.2f} Hz")

        self.results['threshold_comparison'] = results
        return results

    def experiment_4_interp_uv_effect(self) -> Dict[str, np.ndarray]:
        """
        実験4: 無声区間の補間（interp_uv）の効果を検証
        """
        print("\n" + "="*50)
        print("実験4: 無声区間補間の効果")
        print("="*50)

        results = {}

        for interp_uv in [False, True]:
            print(f"\ninterp_uv: {interp_uv}")

            f0 = self.model.infer(
                self.audio_tensor,
                sr=self.sr,
                decoder_mode='local_argmax',
                threshold=0.006,
                interp_uv=interp_uv,
                output_interp_target_length=self.f0_target_length,
            )

            f0_numpy = f0.squeeze().cpu().numpy()
            key = 'with_interp' if interp_uv else 'without_interp'
            results[key] = f0_numpy

            voiced_frames = np.sum(f0_numpy > 0)
            total_frames = len(f0_numpy)

            print(f"  有声フレーム数: {voiced_frames}/{total_frames}")
            if voiced_frames > 0:
                print(f"  平均ピッチ: {np.mean(f0_numpy[f0_numpy > 0]):.2f} Hz")
                print(f"  標準偏差: {np.std(f0_numpy[f0_numpy > 0]):.2f} Hz")

        self.results['interp_comparison'] = results
        return results

    def experiment_5_pitch_range_limits(self) -> Dict[str, np.ndarray]:
        """
        実験5: 異なるピッチ範囲（f0_min/f0_max）での制限を確認
        """
        print("\n" + "="*50)
        print("実験5: ピッチ範囲制限の影響")
        print("="*50)

        pitch_ranges = [
            {'name': '通常の人声', 'f0_min': 80, 'f0_max': 880},
            {'name': '広範囲', 'f0_min': 50, 'f0_max': 2000},
            {'name': '狭範囲（女性）', 'f0_min': 150, 'f0_max': 400},
            {'name': '狭範囲（男性）', 'f0_min': 60, 'f0_max': 250},
        ]

        results = {}

        for range_config in pitch_ranges:
            name = range_config['name']
            f0_min = range_config['f0_min']
            f0_max = range_config['f0_max']

            print(f"\n範囲: {name} (f0_min={f0_min}Hz, f0_max={f0_max}Hz)")

            f0 = self.model.infer(
                self.audio_tensor,
                sr=self.sr,
                decoder_mode='local_argmax',
                threshold=0.006,
                f0_min=f0_min,
                f0_max=f0_max,
                interp_uv=False,
                output_interp_target_length=self.f0_target_length,
            )

            f0_numpy = f0.squeeze().cpu().numpy()
            results[name] = f0_numpy

            valid_f0 = f0_numpy[f0_numpy > 0]
            if len(valid_f0) > 0:
                print(f"  検出範囲: {np.min(valid_f0):.2f} - {np.max(valid_f0):.2f} Hz")
                print(f"  平均: {np.mean(valid_f0):.2f} Hz")
                print(f"  範囲外カット数: {np.sum(valid_f0 >= f0_max) + np.sum(valid_f0 <= f0_min)}")

        self.results['pitch_range_comparison'] = results
        return results

    def experiment_6_output_length_adjustment(self) -> Dict[str, np.ndarray]:
        """
        実験6: 出力長調整機能
        """
        print("\n" + "="*50)
        print("実験6: 出力長調整機能")
        print("="*50)

        target_lengths = [None, 500, 1000, 2000]
        results = {}

        for target_length in target_lengths:
            length_name = 'original' if target_length is None else f'length_{target_length}'
            print(f"\n出力長: {length_name}")

            f0 = self.model.infer(
                self.audio_tensor,
                sr=self.sr,
                decoder_mode='local_argmax',
                threshold=0.006,
                interp_uv=False,
                output_interp_target_length=target_length,
            )

            f0_numpy = f0.squeeze().cpu().numpy()
            results[length_name] = f0_numpy

            print(f"  実際の出力長: {len(f0_numpy)}")
            print(f"  時間解像度: {len(f0_numpy) / (self.audio_length / self.sr):.2f} frames/sec")

        self.results['output_length_comparison'] = results
        return results

    def visualize_results(self):
        """
        実験結果の可視化
        """
        print("\n" + "="*50)
        print("実験7: 結果の可視化")
        print("="*50)

        # 時間軸の作成
        time_axis = np.arange(self.f0_target_length) * (self.hop_size / self.sr)

        # 図の作成
        fig = plt.figure(figsize=(15, 20))

        # 1. 基本的なピッチ推定
        if 'basic' in self.results:
            ax1 = fig.add_subplot(7, 1, 1)
            ax1.plot(time_axis[:len(self.results['basic'])], self.results['basic'], 'b-', linewidth=1)
            ax1.set_title('Basic Pitch Estimation')
            ax1.set_ylabel('Frequency (Hz)')
            ax1.grid(True, alpha=0.3)

        # 2. デコーダー比較
        if 'decoder_comparison' in self.results:
            ax2 = fig.add_subplot(7, 1, 2)
            for decoder, f0 in self.results['decoder_comparison'].items():
                ax2.plot(time_axis[:len(f0)], f0, label=decoder, linewidth=1)
            ax2.set_title('Decoder Mode Comparison')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        # 3. 閾値比較
        if 'threshold_comparison' in self.results:
            ax3 = fig.add_subplot(7, 1, 3)
            for threshold, f0 in self.results['threshold_comparison'].items():
                ax3.plot(time_axis[:len(f0)], f0, label=f'threshold={threshold}', linewidth=1, alpha=0.7)
            ax3.set_title('Threshold Parameter Impact')
            ax3.set_ylabel('Frequency (Hz)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. 補間効果
        if 'interp_comparison' in self.results:
            ax4 = fig.add_subplot(7, 1, 4)
            ax4.plot(time_axis[:len(self.results['interp_comparison']['without_interp'])],
                    self.results['interp_comparison']['without_interp'],
                    'r-', label='without interp', linewidth=1, alpha=0.7)
            ax4.plot(time_axis[:len(self.results['interp_comparison']['with_interp'])],
                    self.results['interp_comparison']['with_interp'],
                    'g-', label='with interp', linewidth=1, alpha=0.7)
            ax4.set_title('Unvoiced Interpolation Effect')
            ax4.set_ylabel('Frequency (Hz)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

        # 5. ピッチ範囲制限
        if 'pitch_range_comparison' in self.results:
            ax5 = fig.add_subplot(7, 1, 5)
            for range_name, f0 in self.results['pitch_range_comparison'].items():
                # Only plot normal and wide range for clarity
                if 'normal' in range_name.lower() or 'wide' in range_name.lower() or '通常' in range_name or '広範囲' in range_name:
                    # Convert Japanese labels to English
                    label_en = range_name
                    if '通常の人声' in range_name:
                        label_en = 'Normal voice (80-880Hz)'
                    elif '広範囲' in range_name:
                        label_en = 'Wide range (50-2000Hz)'
                    elif '狭範囲（女性）' in range_name:
                        label_en = 'Narrow (female, 150-400Hz)'
                    elif '狭範囲（男性）' in range_name:
                        label_en = 'Narrow (male, 60-250Hz)'
                    ax5.plot(time_axis[:len(f0)], f0, label=label_en, linewidth=1, alpha=0.7)
            ax5.set_title('Pitch Range Limitation Effect')
            ax5.set_ylabel('Frequency (Hz)')
            ax5.legend()
            ax5.grid(True, alpha=0.3)

        # 6. 音声波形
        ax6 = fig.add_subplot(7, 1, 6)
        time_audio = np.arange(len(self.audio)) / self.sr
        ax6.plot(time_audio, self.audio, 'k-', linewidth=0.5, alpha=0.5)
        ax6.set_title('Original Audio Waveform')
        ax6.set_ylabel('Amplitude')
        ax6.set_xlabel('Time (s)')
        ax6.grid(True, alpha=0.3)

        # 7. スペクトログラム with ピッチ
        ax7 = fig.add_subplot(7, 1, 7)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(self.audio, hop_length=self.hop_size)), ref=np.max)
        img = ax7.imshow(D, aspect='auto', origin='lower',
                        extent=[0, time_axis[-1], 0, self.sr/2],
                        cmap='magma')

        if 'basic' in self.results:
            # ピッチをオーバーレイ
            ax7_twin = ax7.twinx()
            ax7_twin.plot(time_axis[:len(self.results['basic'])],
                         self.results['basic'],
                         'c-', linewidth=2, label='F0')
            ax7_twin.set_ylabel('F0 (Hz)', color='c')
            ax7_twin.tick_params(axis='y', labelcolor='c')

        ax7.set_title('Spectrogram with Pitch')
        ax7.set_xlabel('Time (s)')
        ax7.set_ylabel('Frequency (Hz)')

        plt.tight_layout()

        # 保存
        output_path = 'fcpe_experiments_results.png'
        plt.savefig(output_path, dpi=100)
        print(f"\nGraph saved: {output_path}")

        plt.show()

        self.results['visualization'] = True

    def run_all_experiments(self):
        """
        すべての実験を実行
        """
        print("\n" + "#"*60)
        print("FCPEコア機能テスト - すべての実験を実行")
        print(f"音声ファイル: {self.audio_path}")
        print(f"デバイス: {self.device}")
        print("#"*60)

        # 各実験の実行
        self.experiment_1_basic_pitch_estimation()
        self.experiment_2_decoder_comparison()
        self.experiment_3_threshold_impact()
        self.experiment_4_interp_uv_effect()
        self.experiment_5_pitch_range_limits()
        self.experiment_6_output_length_adjustment()

        # 結果の可視化
        self.visualize_results()

        print("\n" + "#"*60)
        print("すべての実験が完了しました！")
        print("#"*60)


def main():
    """
    メイン関数
    """
    # 音声ファイルのパスを指定
    audio_path = "test.wav"  # ここに実際の音声ファイルパスを指定

    # デバイスの選択（GPUが利用可能ならcuda、そうでなければcpu）
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # パスの確認
    if not Path(audio_path).exists():
        print(f"エラー: 音声ファイル '{audio_path}' が見つかりません。")
        print("test.wav ファイルを用意するか、audio_path変数を変更してください。")
        return

    try:
        # 実験クラスのインスタンス化
        experiments = FCPEExperiments(audio_path, device)

        # すべての実験を実行
        experiments.run_all_experiments()

    except Exception as e:
        print(f"エラーが発生しました: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()