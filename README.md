# 2026年 大規模言語モデル講座2 最終課題 提出コード

最終提出スコア：`0.73588`

## 公開モデル（Hugging Face）

- **検索用 LLM（Stage B）**：`Ketech/qwen3.5-0.8b-bridge-extractor-v2`（rev `36160549f7e0cf399d1ceca97ce05d7cf7d2a895`）
- **Generator（回答用 LLM・50/50 Model Soup）**：`Ketech/qwen3.5-0.8b-paired-reader-v8-soup`（rev `60c4c8b82af4a5a5bb5f85ac415811cbc17c809f`）
- **Model Soup 構成元**：
  - `Ketech/qwen3.5-0.8b-clean-reader-v7`（rev `ae797e56e5f38920a132898e11346468f4bc5550`）
  - `Ketech/qwen3.5-0.8b-paired-reader-v8`（rev `4fb49c7b190e29993af5c1c5a9e8ff35ea6779fc`）

## ファイル構成と使い方

データ取得・前処理・合成・学習・推論はすべて Google Colab 上で実行した。各 `.py` ファイルは Colab セル上で実行して使用する。

### 1. 検索・推論コード（`inference/`）

- **`inference/rag_inference_final.ipynb`**
  - 最終提出時に Google Colab（無料版 T4 GPU・約 80 分完走）上で実行したノートブック。上から順に実行するだけで提出 JSON を生成する。
  - `[step1.1]` で 4 種検索（`bm25` / `ruri` / `bge` / `qwen`）と配布リランカー `cl-nagoya/ruri-v3-reranker-310m`（`max_length=768`）を指定。
  - 検索拡張セル（`retrieval/01_title_dict_retrieval.py`・`retrieval/02_qplus_rerank_retrieval.py` と同一）を内包し、Stage B 終了直後に `Bridge v2` を GPU メモリから解放して Generator へ入れ替える逐次構成。`[step7.2]`・`[step8.1]` は運営配布ベースラインから未改変。
  - なお、提出時ノートブックとの一致を保つため `[step5.2 two-stage-title-search]` セルを残しているが、直後の検索拡張セルで `retrieve` が上書きされるため実動作には使用していない。

### 2. 検索モジュール（`retrieval/`）

ノートブックの `[step5.1]` 実行後に Colab セルで実行し、`retrieve` 関数を差し替えて使用する。

- **`retrieval/01_title_dict_retrieval.py`**
  - 配布 49,043 記事のタイトル辞書照合・汎用記事除外・長記事内 BM25 による「辞書ベース 10 件構成」。推論ノートブック内に埋込実行するほか、学習データ構築時の検索にも使用。
- **`retrieval/02_qplus_rerank_retrieval.py`**
  - 最終提出の Stage A / B / C 検索処理（`Bridge v2` による対象抽出 → GPU 解放 → 拡張クエリ `質問 + 対象名` による 2 回目 4 種 RRF・全候補最大 75 件の一括再リランク）。推論ノートブック内に埋込実行。
- **`retrieval/train_data_bridge_two_stage_retrieval.py`**（学習データ構築専用・最終推論では不使用）
  - `Bridge v2` を用いた 2 段検索処理。最終提出の推論ノートブックでは使用しておらず、`01_title_dict_retrieval.py` に続けて実行して `training/07_build_paired_v8_data.py` の学習データ構築時のみ使用。

### 3. データ合成・学習コード（`training/`）

番号順（`01` → `08`）に Google Colab（A100 / L4 GPU）上で実行した。各スクリプトは Google Drive 上の作業ディレクトリ `WORK_DIR` を前提としており、データ構築系は検索ノートブックの `[step0.1]〜[step5.1]` を `QUESTION_LIMIT = 0` で実行したセッション上で実行する。各学習スクリプト（`04`・`06`・`08`）のアップロード関数は `PRIVATE = True` で手動呼び出ししてアップロードし、最終課題終了後に Hugging Face 上で Public へ切り替えた。

1. **`training/01_synth_qa_zero_shot.py`**
   - `WORK_DIR` および `retrieval/01_title_dict_retrieval.py` が生成する `title_index_v1.pkl` を前提に Colab で実行。配布 49,043 記事と `cl-nagoya/auto-wiki-qa` の連鎖ペアを `Qwen/Qwen3.5-0.8B`（0-shot, `do_sample=False`）で統合し、方式 A の合成データ（`synth_comp_v2_clean.jsonl`）を生成。
2. **`training/02_synth_qa_question_writer.py`**
   - `WORK_DIR` と `title_index_v1.pkl` を前提に Colab で実行。`JEMHopQA` 合成型 392 例で Question Writer 0.8B（LoRA 3 ep）を学習し、`auto-wiki-qa` 連鎖ペアをサンプリング統合（`do_sample=True, temp=0.7, top_p=0.9`）・機械フィルタして方式 B の合成データ（`synth_comp_v3_writer.jsonl`）を生成。
3. **`training/03_build_bridge_stage_a_cache.py`**
   - `QUESTION_LIMIT = 0` の検索ノートブック上で `01_title_dict_retrieval.py` 実行後に実行し、`JEMHopQA` 合成型と方式 B 合成データの Stage A 検索結果キャッシュ（`bridge_train_stage_a_v2.jsonl`）を構築。
4. **`training/04_train_bridge_extractor_v2.py`**
   - 上記キャッシュ作成後、`WORK_DIR` を設定した Colab で実行。`Qwen/Qwen3.5-0.8B` を LoRA SFT（1 ep）し、元構造へマージして `upload_bridge_v2()` で `Ketech/qwen3.5-0.8b-bridge-extractor-v2` をアップロード。
5. **`training/05_build_clean_v7_data.py`**
   - `QUESTION_LIMIT = 0` の検索ノートブック上で `01_title_dict_retrieval.py` と `[step7.1]`（プロンプト定義のみ）を実行した後に実行し、`clean_v7_raw.jsonl` を構築（※Step 2 の検索には開発途中の旧 v6 検索を使用したが、最終推論では不使用のため本リポジトリには未同梱）。
6. **`training/06_train_clean_v7.py`**
   - `clean_v7_raw.jsonl` 作成後、`WORK_DIR` を設定した Colab で実行。`Qwen/Qwen3.5-0.8B` を LoRA SFT（1 ep）し、元構造へマージして `upload_clean_reader_v7()` で `Ketech/qwen3.5-0.8b-clean-reader-v7` をアップロード。
7. **`training/07_build_paired_v8_data.py`**
   - `QUESTION_LIMIT = 0` の検索ノートブック上で `01_title_dict_retrieval.py`・`train_data_bridge_two_stage_retrieval.py`・`[step7.1]` を実行した後に実行。`Bridge v2` 学習済み質問は辞書ベース 10 件構成、未見質問は 2 段検索で検索し、`paired_v8_raw.jsonl` を構築。
8. **`training/08_train_paired_v8_and_soup.py`**
   - `paired_v8_raw.jsonl` 作成後、`WORK_DIR` を設定した Colab で実行。`Qwen/Qwen3.5-0.8B` を LoRA SFT（1 ep）して `upload_paired_reader_v8("adapter_final", soup_alpha=1.0)` で `Ketech/qwen3.5-0.8b-paired-reader-v8` をアップロードし、同関数の `soup_alpha=0.5` で `clean-v7` との 50/50 重み平均モデル `Ketech/qwen3.5-0.8b-paired-reader-v8-soup` を作成・アップロード。
