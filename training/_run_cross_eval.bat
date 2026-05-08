@echo off
setlocal

set PYTHON=C:\paper-03\.venv\Scripts\python.exe
set SCRIPT=C:\paper-03\training\eval_with_predictions.py
set CBIS_VAL=C:\paper-03\data\processed\cbis_baseline_val_cached_server.csv
set CMMD_VAL=C:\paper-03\data\processed\cmmd_baseline_val_server.csv
set RUNS=C:\paper-03\training\runs
set LOGDIR=C:\paper-03\training\runs\_cross_eval

if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo === CBIS to CMMD cross-population eval ===

if exist "%RUNS%\cbis_resnet50_aug_s42_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_resnet50_aug_s42_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s42_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s42_e10\cross_eval" >> "%LOGDIR%\cbis_r50_s42_to_cmmd.log" 2>> "%LOGDIR%\cbis_r50_s42_to_cmmd.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s123_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_resnet50_aug_s123_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s123_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s123_e10\cross_eval" >> "%LOGDIR%\cbis_r50_s123_to_cmmd.log" 2>> "%LOGDIR%\cbis_r50_s123_to_cmmd.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s7_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_resnet50_aug_s7_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s7_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s7_e10\cross_eval" >> "%LOGDIR%\cbis_r50_s7_to_cmmd.log" 2>> "%LOGDIR%\cbis_r50_s7_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammoclip_b5_aug_s42_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\cross_eval" >> "%LOGDIR%\cbis_mclip_s42_to_cmmd.log" 2>> "%LOGDIR%\cbis_mclip_s42_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammoclip_b5_aug_s123_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\cross_eval" >> "%LOGDIR%\cbis_mclip_s123_to_cmmd.log" 2>> "%LOGDIR%\cbis_mclip_s123_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammoclip_b5_aug_s7_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\cross_eval" >> "%LOGDIR%\cbis_mclip_s7_to_cmmd.log" 2>> "%LOGDIR%\cbis_mclip_s7_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s42_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammofm_bman_aug_s42_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s42_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s42_e10\cross_eval" >> "%LOGDIR%\cbis_mfm_s42_to_cmmd.log" 2>> "%LOGDIR%\cbis_mfm_s42_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s123_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammofm_bman_aug_s123_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s123_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s123_e10\cross_eval" >> "%LOGDIR%\cbis_mfm_s123_to_cmmd.log" 2>> "%LOGDIR%\cbis_mfm_s123_to_cmmd.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s7_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_mammofm_bman_aug_s7_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s7_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s7_e10\cross_eval" >> "%LOGDIR%\cbis_mfm_s7_to_cmmd.log" 2>> "%LOGDIR%\cbis_mfm_s7_to_cmmd.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_dinov2_b14_lr1e5_aug_s42_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\cross_eval" >> "%LOGDIR%\cbis_dino1e5_s42_to_cmmd.log" 2>> "%LOGDIR%\cbis_dino1e5_s42_to_cmmd.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_dinov2_b14_lr1e5_aug_s123_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\cross_eval" >> "%LOGDIR%\cbis_dino1e5_s123_to_cmmd.log" 2>> "%LOGDIR%\cbis_dino1e5_s123_to_cmmd.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\cross_eval\val_predictions.csv" (echo SKIP cbis_dinov2_b14_lr1e5_aug_s7_e10->cmmd) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\best.pt" --manifest "%CMMD_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\cross_eval" >> "%LOGDIR%\cbis_dino1e5_s7_to_cmmd.log" 2>> "%LOGDIR%\cbis_dino1e5_s7_to_cmmd.err"
)

echo === CMMD to CBIS cross-population eval ===

if exist "%RUNS%\cmmd_resnet50_aug_s42_e10\cross_eval\val_predictions.csv" (echo SKIP cmmd_resnet50_aug_s42_e10->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s42_e10\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s42_e10\cross_eval" >> "%LOGDIR%\cmmd_r50_s42_to_cbis.log" 2>> "%LOGDIR%\cmmd_r50_s42_to_cbis.err"
)

if exist "%RUNS%\cmmd_resnet50_aug_s123_e10\cross_eval\val_predictions.csv" (echo SKIP cmmd_resnet50_aug_s123_e10->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s123_e10\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s123_e10\cross_eval" >> "%LOGDIR%\cmmd_r50_s123_to_cbis.log" 2>> "%LOGDIR%\cmmd_r50_s123_to_cbis.err"
)

if exist "%RUNS%\cmmd_resnet50_aug_e10_for_cross\cross_eval\val_predictions.csv" (echo SKIP cmmd_resnet50_aug_e10_for_cross->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_e10_for_cross\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_e10_for_cross\cross_eval" >> "%LOGDIR%\cmmd_r50_cross_to_cbis.log" 2>> "%LOGDIR%\cmmd_r50_cross_to_cbis.err"
)

if exist "%RUNS%\cmmd_dinov2_b14_e5_seed42\cross_eval\val_predictions.csv" (echo SKIP cmmd_dinov2_b14_e5_seed42->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_dinov2_b14_e5_seed42\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_dinov2_b14_e5_seed42\cross_eval" >> "%LOGDIR%\cmmd_dino_to_cbis.log" 2>> "%LOGDIR%\cmmd_dino_to_cbis.err"
)

if exist "%RUNS%\cmmd_mammoclip_b5_e5_seed42\cross_eval\val_predictions.csv" (echo SKIP cmmd_mammoclip_b5_e5_seed42->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_mammoclip_b5_e5_seed42\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_mammoclip_b5_e5_seed42\cross_eval" >> "%LOGDIR%\cmmd_mclip_to_cbis.log" 2>> "%LOGDIR%\cmmd_mclip_to_cbis.err"
)

if exist "%RUNS%\cmmd_mammofm_bman_e5_seed42\cross_eval\val_predictions.csv" (echo SKIP cmmd_mammofm_bman_e5_seed42->cbis) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_mammofm_bman_e5_seed42\best.pt" --manifest "%CBIS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_mammofm_bman_e5_seed42\cross_eval" >> "%LOGDIR%\cmmd_mfm_to_cbis.log" 2>> "%LOGDIR%\cmmd_mfm_to_cbis.err"
)

echo === Cross-population eval DONE ===
