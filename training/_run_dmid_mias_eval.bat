@echo off
setlocal

set PYTHON=C:\paper-03\.venv\Scripts\python.exe
set SCRIPT=C:\paper-03\training\eval_with_predictions.py
set DMID_VAL=C:\paper-03\data\processed\dmid_val_server.csv
set MIAS_VAL=C:\paper-03\data\processed\mias_val_server.csv
set RUNS=C:\paper-03\training\runs
set LOGDIR=C:\paper-03\training\runs\_dmid_mias_eval

if not exist "%LOGDIR%" mkdir "%LOGDIR%"

echo === CBIS-trained models on DMID ===

if exist "%RUNS%\cbis_resnet50_aug_s42_e10\dmid_eval\val_predictions.csv" (echo SKIP r50_s42->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s42_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s42_e10\dmid_eval" >> "%LOGDIR%\cbis_r50_s42_to_dmid.log" 2>> "%LOGDIR%\cbis_r50_s42_to_dmid.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s7_e10\dmid_eval\val_predictions.csv" (echo SKIP r50_s7->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s7_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s7_e10\dmid_eval" >> "%LOGDIR%\cbis_r50_s7_to_dmid.log" 2>> "%LOGDIR%\cbis_r50_s7_to_dmid.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s123_e10\dmid_eval\val_predictions.csv" (echo SKIP r50_s123->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s123_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s123_e10\dmid_eval" >> "%LOGDIR%\cbis_r50_s123_to_dmid.log" 2>> "%LOGDIR%\cbis_r50_s123_to_dmid.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\dmid_eval\val_predictions.csv" (echo SKIP mclip_s42->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\dmid_eval" >> "%LOGDIR%\cbis_mclip_s42_to_dmid.log" 2>> "%LOGDIR%\cbis_mclip_s42_to_dmid.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\dmid_eval\val_predictions.csv" (echo SKIP mclip_s7->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\dmid_eval" >> "%LOGDIR%\cbis_mclip_s7_to_dmid.log" 2>> "%LOGDIR%\cbis_mclip_s7_to_dmid.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\dmid_eval\val_predictions.csv" (echo SKIP mclip_s123->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\dmid_eval" >> "%LOGDIR%\cbis_mclip_s123_to_dmid.log" 2>> "%LOGDIR%\cbis_mclip_s123_to_dmid.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s42_e10\dmid_eval\val_predictions.csv" (echo SKIP mfm_s42->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s42_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s42_e10\dmid_eval" >> "%LOGDIR%\cbis_mfm_s42_to_dmid.log" 2>> "%LOGDIR%\cbis_mfm_s42_to_dmid.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s7_e10\dmid_eval\val_predictions.csv" (echo SKIP mfm_s7->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s7_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s7_e10\dmid_eval" >> "%LOGDIR%\cbis_mfm_s7_to_dmid.log" 2>> "%LOGDIR%\cbis_mfm_s7_to_dmid.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s123_e10\dmid_eval\val_predictions.csv" (echo SKIP mfm_s123->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s123_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s123_e10\dmid_eval" >> "%LOGDIR%\cbis_mfm_s123_to_dmid.log" 2>> "%LOGDIR%\cbis_mfm_s123_to_dmid.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\dmid_eval\val_predictions.csv" (echo SKIP dino_s42->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\dmid_eval" >> "%LOGDIR%\cbis_dino_s42_to_dmid.log" 2>> "%LOGDIR%\cbis_dino_s42_to_dmid.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\dmid_eval\val_predictions.csv" (echo SKIP dino_s7->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\dmid_eval" >> "%LOGDIR%\cbis_dino_s7_to_dmid.log" 2>> "%LOGDIR%\cbis_dino_s7_to_dmid.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\dmid_eval\val_predictions.csv" (echo SKIP dino_s123->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\best.pt" --manifest "%DMID_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\dmid_eval" >> "%LOGDIR%\cbis_dino_s123_to_dmid.log" 2>> "%LOGDIR%\cbis_dino_s123_to_dmid.err"
)

echo === CBIS-trained models on MIAS ===

if exist "%RUNS%\cbis_resnet50_aug_s42_e10\mias_eval\val_predictions.csv" (echo SKIP r50_s42->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s42_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s42_e10\mias_eval" >> "%LOGDIR%\cbis_r50_s42_to_mias.log" 2>> "%LOGDIR%\cbis_r50_s42_to_mias.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s7_e10\mias_eval\val_predictions.csv" (echo SKIP r50_s7->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s7_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s7_e10\mias_eval" >> "%LOGDIR%\cbis_r50_s7_to_mias.log" 2>> "%LOGDIR%\cbis_r50_s7_to_mias.err"
)

if exist "%RUNS%\cbis_resnet50_aug_s123_e10\mias_eval\val_predictions.csv" (echo SKIP r50_s123->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_resnet50_aug_s123_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_resnet50_aug_s123_e10\mias_eval" >> "%LOGDIR%\cbis_r50_s123_to_mias.log" 2>> "%LOGDIR%\cbis_r50_s123_to_mias.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\mias_eval\val_predictions.csv" (echo SKIP mclip_s42->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s42_e10\mias_eval" >> "%LOGDIR%\cbis_mclip_s42_to_mias.log" 2>> "%LOGDIR%\cbis_mclip_s42_to_mias.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\mias_eval\val_predictions.csv" (echo SKIP mclip_s7->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s7_e10\mias_eval" >> "%LOGDIR%\cbis_mclip_s7_to_mias.log" 2>> "%LOGDIR%\cbis_mclip_s7_to_mias.err"
)

if exist "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\mias_eval\val_predictions.csv" (echo SKIP mclip_s123->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammoclip_b5_aug_s123_e10\mias_eval" >> "%LOGDIR%\cbis_mclip_s123_to_mias.log" 2>> "%LOGDIR%\cbis_mclip_s123_to_mias.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s42_e10\mias_eval\val_predictions.csv" (echo SKIP mfm_s42->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s42_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s42_e10\mias_eval" >> "%LOGDIR%\cbis_mfm_s42_to_mias.log" 2>> "%LOGDIR%\cbis_mfm_s42_to_mias.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s7_e10\mias_eval\val_predictions.csv" (echo SKIP mfm_s7->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s7_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s7_e10\mias_eval" >> "%LOGDIR%\cbis_mfm_s7_to_mias.log" 2>> "%LOGDIR%\cbis_mfm_s7_to_mias.err"
)

if exist "%RUNS%\cbis_mammofm_bman_aug_s123_e10\mias_eval\val_predictions.csv" (echo SKIP mfm_s123->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_mammofm_bman_aug_s123_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_mammofm_bman_aug_s123_e10\mias_eval" >> "%LOGDIR%\cbis_mfm_s123_to_mias.log" 2>> "%LOGDIR%\cbis_mfm_s123_to_mias.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\mias_eval\val_predictions.csv" (echo SKIP dino_s42->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s42_e10\mias_eval" >> "%LOGDIR%\cbis_dino_s42_to_mias.log" 2>> "%LOGDIR%\cbis_dino_s42_to_mias.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\mias_eval\val_predictions.csv" (echo SKIP dino_s7->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s7_e10\mias_eval" >> "%LOGDIR%\cbis_dino_s7_to_mias.log" 2>> "%LOGDIR%\cbis_dino_s7_to_mias.err"
)

if exist "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\mias_eval\val_predictions.csv" (echo SKIP dino_s123->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cbis-ddsm --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cbis_dinov2_b14_lr1e5_aug_s123_e10\mias_eval" >> "%LOGDIR%\cbis_dino_s123_to_mias.log" 2>> "%LOGDIR%\cbis_dino_s123_to_mias.err"
)

echo === CMMD-trained models on DMID ===

if exist "%RUNS%\cmmd_resnet50_aug_s42_e10\dmid_eval\val_predictions.csv" (echo SKIP cmmd_r50_s42->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s42_e10\best.pt" --manifest "%DMID_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s42_e10\dmid_eval" >> "%LOGDIR%\cmmd_r50_s42_to_dmid.log" 2>> "%LOGDIR%\cmmd_r50_s42_to_dmid.err"
)

if exist "%RUNS%\cmmd_resnet50_aug_s123_e10\dmid_eval\val_predictions.csv" (echo SKIP cmmd_r50_s123->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s123_e10\best.pt" --manifest "%DMID_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s123_e10\dmid_eval" >> "%LOGDIR%\cmmd_r50_s123_to_dmid.log" 2>> "%LOGDIR%\cmmd_r50_s123_to_dmid.err"
)

if exist "%RUNS%\cmmd_mammoclip_b5_e5_seed42\dmid_eval\val_predictions.csv" (echo SKIP cmmd_mclip->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_mammoclip_b5_e5_seed42\best.pt" --manifest "%DMID_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_mammoclip_b5_e5_seed42\dmid_eval" >> "%LOGDIR%\cmmd_mclip_to_dmid.log" 2>> "%LOGDIR%\cmmd_mclip_to_dmid.err"
)

if exist "%RUNS%\cmmd_dinov2_b14_e5_seed42\dmid_eval\val_predictions.csv" (echo SKIP cmmd_dino->dmid) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_dinov2_b14_e5_seed42\best.pt" --manifest "%DMID_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_dinov2_b14_e5_seed42\dmid_eval" >> "%LOGDIR%\cmmd_dino_to_dmid.log" 2>> "%LOGDIR%\cmmd_dino_to_dmid.err"
)

echo === CMMD-trained models on MIAS ===

if exist "%RUNS%\cmmd_resnet50_aug_s42_e10\mias_eval\val_predictions.csv" (echo SKIP cmmd_r50_s42->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s42_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s42_e10\mias_eval" >> "%LOGDIR%\cmmd_r50_s42_to_mias.log" 2>> "%LOGDIR%\cmmd_r50_s42_to_mias.err"
)

if exist "%RUNS%\cmmd_resnet50_aug_s123_e10\mias_eval\val_predictions.csv" (echo SKIP cmmd_r50_s123->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_resnet50_aug_s123_e10\best.pt" --manifest "%MIAS_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_resnet50_aug_s123_e10\mias_eval" >> "%LOGDIR%\cmmd_r50_s123_to_mias.log" 2>> "%LOGDIR%\cmmd_r50_s123_to_mias.err"
)

if exist "%RUNS%\cmmd_mammoclip_b5_e5_seed42\mias_eval\val_predictions.csv" (echo SKIP cmmd_mclip->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_mammoclip_b5_e5_seed42\best.pt" --manifest "%MIAS_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_mammoclip_b5_e5_seed42\mias_eval" >> "%LOGDIR%\cmmd_mclip_to_mias.log" 2>> "%LOGDIR%\cmmd_mclip_to_mias.err"
)

if exist "%RUNS%\cmmd_dinov2_b14_e5_seed42\mias_eval\val_predictions.csv" (echo SKIP cmmd_dino->mias) else (
  %PYTHON% -u %SCRIPT% --checkpoint "%RUNS%\cmmd_dinov2_b14_e5_seed42\best.pt" --manifest "%MIAS_VAL%" --dataset cmmd --mode cached_npy --target_size 518 --batch_size 32 --num_workers 4 --output_dir "%RUNS%\cmmd_dinov2_b14_e5_seed42\mias_eval" >> "%LOGDIR%\cmmd_dino_to_mias.log" 2>> "%LOGDIR%\cmmd_dino_to_mias.err"
)

echo === DMID + MIAS eval DONE ===
