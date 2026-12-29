#!/usr/bin/env bash
# Rebuilds ratings and predictions from the latest ESPN data and writes docs/data.json
set -euo pipefail
mkdir -p data
if [ ! -d data/hoopR-mbb-data/.git ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --sparse https://github.com/sportsdataverse/hoopR-mbb-data data/hoopR-mbb-data
  git -C data/hoopR-mbb-data sparse-checkout set --no-cone '/torvik/2027_team_results.csv' '/mbb/schedules/parquet/mbb_schedule_202[1-7].parquet' '/mbb/team_box/parquet/team_box_202[1-7].parquet' '/mbb/player_box/parquet/player_box_202[2-7].parquet'
else
  git -C data/hoopR-mbb-data fetch --depth 1 origin && git -C data/hoopR-mbb-data reset -q --hard FETCH_HEAD
fi
cd model
export DATA_DIR=../data/hoopR-mbb-data
python build.py
python stage_men.py
python export.py
