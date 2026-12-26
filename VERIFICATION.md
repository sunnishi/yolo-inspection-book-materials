# 実行確認の記録

## 2026年12月26日　v1.2.0

macOS 27.2・Apple M1・Python 3.12.15・CPUで、公開中のv1.1.0を新しい環境へ入れ、本の順に全コマンドを動かしました。

- v1.1.0の `requirements-yolo.txt` はPyTorchの版を指定していなかったため、torch 2.16.0が入りました。12エポックの学習は終わりますが、mAP50–95はval 0.897・test 0.901となり、本の0.885・0.882と一致しませんでした。
- v1.2.0の `requirements-yolo.txt`（torch 2.15.0、torchvision 0.29.2、onnx 1.23.2、onnxruntime 1.32.0、onnxslim 0.1.99を追加）で入れ直すと、学習の各エポックの損失と指標、val・testのmAP、L00_001.pngの候補のスコアが、12月9日の記録と一致しました。モデルのハッシュは学習し直すたびに変わります。
- ONNX比較も、既定の形（--rect）で20枚中19枚・最大差0.155、正方形で20枚中20枚となり、記録と一致しました。
- 3エポック・入力320の短い学習は、この版ではvalのmAP50–95が0.376、欠陥が0.0001でした（12月17日の記録は旧環境の値です）。
- 100エポック（batch 8、学習名baseline）を初めて完走させました。951秒、val・testともmAP50 1.000・mAP50–95 0.967。val・testの20枚を判定規約に通すと、OK 8・NG 8・REVIEW（CONNECTOR_UNCERTAIN）4で、描いた内容と一致しました。学習と試験の画像は同じプログラムで描いたもので、工場での性能を示しません。
- 自動テスト37件が成功しました。

Windows、GPU、実カメラ、PLCは確認していません。

## 2026年12月17日　v1.1.0

macOS・Python 3.12.15。37件の自動テスト、予定6個と受信5件の照合、時間を選べる演習（10分・9分・8分）を確認しました。デモは固定候補、しきい値比較は手作りスコアです。

第8章の追加実験は旧環境のUltralytics 8.4.123、torch 2.14.0、CPUで実行。教材画像をseed 42で分割し、yolo26n.pt、入力320、3エポック、バッチ4で学習しました。val 10枚に欠陥の正解枠は4件、欠陥AP50–95は0でした。学習側L00_001.pngを入力640で一枚推論すると候補0件、REVIEW / PART_COUNT。別実験のため、下記の数値との比較から個別の要因は特定できません。追加実験の記録は verification/short_run.json にまとめています。重みは同梱していません。

## 旧版の記録

以下は12月9日当時の環境、判定規約と記録です。今回の追加試験では、この12エポックの学習やONNX変換を再実行していません。

確認日：2026年12月9日。macOS 27.2、Apple M1、Python 3.12.15、CPUで確認しました。依存パッケージの版は `environment-tested.json`、全パッケージの一覧は `verification/pip_freeze.txt` にあります。

## 環境を作り直した理由

初版（2026年9月8日）はPython 3.10・numpy 2.2.6・Ultralytics 8.4.123で確認しました。改訂にあたりUltralyticsを8.4.231へ上げたところ、macOSではnumpy 2.0〜2.3.4を除外する条件があるため、固定したnumpy 2.2.6と両立せず、`pip install -r requirements-yolo.txt` が `ResolutionImpossible` で止まりました。Python 3.10のサポート終了（2026年10月）も踏まえ、Python 3.12・numpy 2.5.5で作り直し、以下をすべて実行し直しました。

## 判定・保存・データ準備

`demo.py` で教材画像60枚と12の人工グループを作り、`prepare_dataset.py` でtrain 40枚／val 10枚／test 10枚に分けました（グループは8／2／2、testはL05・L07、valはL02・L08）。同じハッシュの画像が分割をまたいでいないことを確認しました。合成教材のプログラム試験で、製造ロットの独立性を確かめた記録ではありません。

固定候補の判定結果は、ok＝OK/RULES_SATISFIED、defect＝NG/DEFECT_HIGH、missing＝REVIEW/CONNECTOR_UNCERTAIN、dark＝REVIEW/DARK_IMAGE（明るさの平均9.33）、unreadable＝ERROR/IMAGE_UNREADABLE。初版と同じでした。保存物は `verification/fixed_candidates/` にあります。

自動テスト29件がすべて成功しました（0.271秒）。

## YOLOの学習・検証・推論

YOLO26nで、学習用40枚を12エポック、入力640、batch 4、device cpuで学習しました（約114.5秒）。100エポックの完走は、上の12月26日の記録で確かめました。エポックごとの値は `verification/training_epochs.csv` です。

同じbest.ptで、valとtestを `validate_model.py` で評価しました。testの結果を見てモデルやしきい値を変えてはいません。

| 分割 | 枚数 | 対象数 | mAP50 | mAP50–95 |
| --- | --- | --- | --- | --- |
| val | 10 | 22 | 1.000 | 0.885 |
| test | 10 | 22 | 1.000 | 0.882 |

合成教材の物体検出の指標で、製品判定の正しさや工場での見逃し率を表すものではありません。

`inspect_image.py` で L00_001.png を判定した結果は `REVIEW / PART_COUNT` でした。部品の候補が3つ（0.413・0.241・0.165）出て1個に決まらず、最大の0.413も部品の採用下限0.70に届きません。欠陥候補は0.737、コネクタは0.819でした。処理と保存は正常に終わり、終了コードは0です。保存物は `verification/model_prediction/` にあります。

試験したモデルのSHA-256：

```text
ee1dcb7f1530887b69304b9859a886da6ed8fa290ce2b509a2d7302ecf78b167
```

## ONNXへの変換と比較

`onnx_compare.py` で best.pt をONNX（640×640固定）に書き出し、val・test各10枚を3回ずつ推論して比べました（ONNX Runtime 1.32.0。書き出しのときにUltralyticsが onnx 1.23.2 を追加で入れました）。

| 比べ方 | 判定の一致 | 強い候補のスコアの最大差 |
| --- | --- | --- |
| .ptは既定（rect=True） | 20枚中19枚 | 0.155 |
| .ptもrect=False | 20枚中20枚 | 0.0001未満 |

処理時間（test 10枚×3回、rect=False）は、.ptが中央値56.3 ms・95パーセンタイル58.0 ms・最大856.0 ms、ONNXが中央値32.8 ms・95パーセンタイル41.1 ms・最大200.9 msでした。最大値は初回の準備を含みます。結果は `verification/onnx_compare_*.json` にあります。

第三者の学習済みの重みと、今回学習した重みは配布物に含めません。

## 今回確認していないこと

Windowsでの動作、GPU/CUDA/MPS、実カメラ、PLC、排出装置、長時間の連続運転、電源断、工場の画像に対する精度は未検証です。端末によって依存パッケージの解決が変わることがあります。本番への適用範囲は、本文の受入試験で確かめた条件に限ってください。
