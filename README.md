# 『製造業のための YOLO画像検査 実装と運用の実務』教材

## まず、6個のうち返事がなかった製品を探す

[v1.2.0 の教材ZIP](https://github.com/sunnishi/yolo-inspection-book-materials/releases/download/v1.2.0/yolo_inspection_materials.zip) を展開します。Pythonなしでも、展開した lab/index.html をブラウザーで開けば、第10章の再検査時間を変更できます。8分の場合に候補Bが外れる理由を考えてください。

Python 3.12では展開したフォルダーで、Windowsなら `py -3.12 reconcile.py`、macOSなら `python3.12 reconcile.py` を実行します。外部ライブラリは不要です。lab/plan.csv の予定6個を基準に lab/received.csv の5件を照合します。未着P02と報告済みエラーP06は別欄に出ます。不良3個のうち自動OKはP03だけです。

- 期限後の集計用です。1個につき採用した結果は1件まで。未着はERRORに補い、未知・重複IDは停止します。物理的な隔離の成否は別に確認します。
- 教材v1.1.0からはコネクタ枠が部品からはみ出すと要確認です。枠全体が部品に収まる製品を仮定します。取付位置、角度、深さは別の試験が必要です。画像のreadableは真偽値のTrueのみ成功として扱います。
- 旧版の再現には [v1.0.1](https://github.com/sunnishi/yolo-inspection-book-materials/releases/tag/v1.0.1) を使ってください。

v1.2.0（2026年12月26日）　本の数値がそのまま再現するよう、`requirements-yolo.txt` にPyTorchとONNX関係の版も固定しました（v1.1.0まではPyTorchの版が決まっておらず、入れる時期によって学習の数値が変わりました）。モデルのパスが違うときなどに、原因を画面にも表示します。判定規約と教材画像は変えていません。

v1.0.1（2026年12月16日）　分割をまたいで同じ画像が入っていないか、ファイル全体に加え、復号後のRGB画素と寸法でも確認します。グループ名や製品IDの前後に空白があれば、修正を促して処理を止めます。切り抜きや類似画像は別途確認してください。

書籍『製造業のための YOLO画像検査 実装と運用の実務』（西城戸 亮、2026年12月 改訂版）の補助コードです。


著者：西城戸 亮／2026年12月 改訂版。実工場の検証済みシステムではありません。

実PLCへの書込み、カメラ制御、排出動作は含みません。四状態の判定・保存、データ検査と分割、Ultralyticsでの学習・評価・一枚推論を学ぶコードです。

## 初回の実行

Python 3.12がインストール済みであることを確認し、このフォルダ（`demo.py` が見える場所）を作業場所にします。ターミナルで `cd` と半角スペースを入力し、フォルダをドラッグしてEnterを押すと移動できます。Windows PowerShellは `py -3.12 --version`、macOSは `python3.12 --version` で存在を確認します。見つからなければPython公式の案内に従って導入します。

Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-core.txt
.venv\Scripts\python demo.py
.venv\Scripts\python -m unittest discover -s tests -v
```

macOS：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-core.txt
.venv/bin/python demo.py
.venv/bin/python -m unittest discover -s tests -v
```

以降の `python` は上記の仮想環境の実行ファイルへ必ず置き換えます。環境は自動で有効化されません。

## データ準備から実モデルへ

```text
python prepare_dataset.py --root demo --manifest demo/manifest.csv --out dataset --seed 42
python -m pip install -r requirements-yolo.txt
python train.py --data dataset/dataset.yaml --model yolo26n.pt --epochs 100 --imgsz 640 --batch 8 --device cpu --name baseline
python validate_model.py --model runs/baseline/weights/best.pt --data dataset/dataset.yaml --split val --name baseline_val
```

100エポックは時間がかかります。教材で試すだけなら、先に `--epochs 12 --batch 4 --name book_smoke` で学習し、以降の `baseline` を `book_smoke` に読み替えてください（本の第8章の実験と同じ設定です）。

モデル・設定の選択が終わったら、同じ構成を `--split test --name baseline_test` で最終評価します。実験・データの出力先は既存フォルダを上書きしません。再実行は新しい名前を指定します。

```text
python inspect_image.py --image demo/images/L00_001.png --model runs/baseline/weights/best.pt --config config.json --out results --device cpu
python threshold_sweep.py
python onnx_compare.py --model runs/baseline/weights/best.pt --images dataset/images/test --out results/onnx_compare_test.json
python evaluate.py --csv results/threshold_example/products_B.csv --out results/product_metrics.json
```

`demo.py` は60枚の画像をプログラムで描き、12グループを付けます。グループは実際の製造ロットではありません。分割は40/10/10枚。合成画像は光学・実製品の評価を代替しません。`threshold_sweep.py` の数値は手設計したスコアの計算結果で、モデルの出力ではありません。

## 保存されるもの

`demo/demo_results.json` は判定デモの出力一覧。`results/demo/<ID>/` は元画像、注釈画像、record.json。`dataset/summary.json` は分割と対象数。学習結果は `runs/<実験名>/`。検証は `book_metrics.json`。製品単位の評価は `evaluate.py` の出力JSONです。

`inspect_image.py` は正常な処理・保存完了で終了コード0、エラー状態で2、保存不能で3を返します。NGやREVIEWでも正常終了し得ます。品質はJSONのstatusで読みます。終了コード0を製品OKとして扱わないでください。

検出候補の数値が不正な場合、描画やJSONを壊さないよう候補を落とし、ERRORとして記録します。画像を開けない場合はJSONのみになります。保存先が書込不能の場合は証跡自体が残せないため、stderrとプロセス監視で検知します。

## 適用範囲と権利

実行確認した環境と試験範囲はVERIFICATION.md、実際の出力は`verification/`フォルダーを参照してください。実機のPLC、Windows、GPU、工場での性能は、その記録がない限り未検証です。

独自コードと教材は本書の学習・評価のためのものです。第三者のライブラリ、重み、モデルの利用条件は別途適用されます。UltralyticsはAGPL-3.0／Enterpriseを案内しています。公開データや未知の重みを、権利確認なしに本教材へ混ぜないでください。コードの本番適用は、本文の受入試験を終えた範囲で判断します。
