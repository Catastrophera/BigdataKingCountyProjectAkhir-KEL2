set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1
script="${1:?Sebutkan nama skrip, contoh: bash run.sh 02_cleaning.py}"
name="${script%.py}"
mkdir -p output
echo "Menjalankan $script (log Spark: output/$name.log)"
docker compose exec -T spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --driver-memory 2g --executor-memory 2g \
  "/opt/scripts/$script" 2> "output/$name.log" | tee "output/$name.txt" \
  || { echo "GAGAL. Isi akhir log:"; tail -n 30 "output/$name.log"; exit 1; }
