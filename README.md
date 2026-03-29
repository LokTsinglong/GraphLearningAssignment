# 作业提交清单
请提交一个 zip（或同等形式）文件，包含：

1) `report.pdf`  
- 2~4 页，描述模型、训练细节、实验结果（valid 指标 + 你认为最好的设置）、你做的尝试/消融

2) `pred_test.csv`  
- 格式见 FORMAT_SPEC.md  
- 必须覆盖 test split 的所有 `graph_id`

3) `code/`  
- 你的训练/推理代码（可运行）
- 依赖说明（例如 `requirements.txt` 或 README）

###  Train
```bash
python train.py --data_dir ./student_release --export_only --ckpt_path ./student_release/best_model.pt --export_test_csv pred_test.csv
```
###  Test
```bash
python evaluate_predictions.py --data_dir ./release_out/student_release --pred_csv pred_test.csv    
```