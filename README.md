# PySlowFast ストリームリットデモ

PySlowFast を利用した行動認識アプリケーションの最小構成です。Streamlit 上で手元の動画をアップロードし、Meta が公開する SlowFast モデルによる推論結果を可視化します。

## セットアップと実行

1. [uv](https://github.com/astral-sh/uv) をインストールします。
2. 依存関係を同期します。
   ```bash
   uv sync
   ```
3. PyTorchVideo のラベル定義から `kinetics_400.txt` を生成します。
   ```bash
   uv run python scripts/download_assets.py
   ```
   > PyTorchVideo が利用できない環境では `class_0`〜`class_399` のプレースホルダを生成します。公式ラベルを使用する場合は、生成されたファイルを Kinetics-400 の実際のリストで置き換えてください。

4. アプリを起動します。
    ```bash
    uv run streamlit run slowfast_app/ui/streamlit_app.py
    ```

## SlowFast の特徴

- 二経路構造: Slow パスが低 fps・広い受容野でコンテキストを捉え、Fast パスが高速サンプリングで動きの変化を追跡します。
- 効率的な計算量: Fast パスはチャネル数を α 倍圧縮し、計算コストを抑えながら時間分解能を確保します。
- Lateral Fusion: Fast パスの高周波特徴を 1×1×1 畳み込みと時間方向の整列で Slow パスへ注入し、精度を向上させます。
- Kinetics 事前学習: 400 クラスの大規模データで学習済みの重みを Torch Hub から取得でき、転移学習やデモに即利用できます。

## アーキテクチャと処理フロー

SlowFast は 3D ResNet50 ベースの `Slow` ブランチと、チャネルを 1/8〜1/4 に削減した `Fast` ブランチから構成されます。双方は同一の動画を異なる時間ステップで受け取り、ステージごとに特徴マップを結合します。代表的なハイパーパラメータは α=4 (fps 比)、β=1/8 (チャネル比)、τ=16 (Slow のストライド) です。

本リポジトリの前処理では `UniformTemporalSubsample` で 32 フレームを抽出し、`ShortSideScale` と `CenterCrop` で 256×256 に統一します。その後 `PackPathway` が Slow/ Fast のテンソルを生成し、Torch Hub (`facebookresearch/pytorchvideo`, `slowfast_r50`) の事前学習済みモデルへ投入します。推論結果はソフトマックスで確率化し、上位 K クラスを UI に表示します。推論時には UI から動画をアップロードしてください。GPU/CPU/MPS いずれでも動作しますが、CUDA GPU が最も高速です。

```
入力動画
  └─ 前処理 (リサイズ / 正規化 / Temporal Subsample)
       ├─ Slow パス (低 fps, 3D ResNet50, チャネル数 C)
       │     └─ 高級特徴 + Fast 情報を lateral で統合
       └─ Fast パス (高 fps, チャネル数 βC)
             └─ 高周波運動特徴
                 ↓
           融合 (1×1×1 Conv, アップサンプリング)
                 ↓
           分類ヘッド (Global Pool → FC)
                 ↓
           Kinetics-400 上位確率
```

## ディレクトリ構成

- `slowfast_app/` – モデル読み込み、前処理パイプライン、Streamlit UI。
- `configs/` – アプリ既定値 (`configs/default.yaml`)。
- `scripts/` – デモアセット取得スクリプト。
- `assets/` – ラベルファイルや任意の参考素材を配置 (バージョン管理対象外)。

開発ルールは `AGENTS.md` を参照してください。
