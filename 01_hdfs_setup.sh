set -euo pipefail
cd "$(dirname "$0")"
export MSYS_NO_PATHCONV=1   

if [ ! -f data/kc_house_data.csv ]; then
  echo "ERROR: taruh kc_house_data.csv di folder data/ dulu."; exit 1
fi

nn() { docker compose exec -T namenode "$@"; }

echo "== 1. Menyalakan cluster"
docker compose up -d --build

echo "== 2. Menunggu NameNode dan DataNode"
ok=0
for i in $(seq 1 60); do
  if docker compose exec -T namenode hdfs dfsadmin -report | grep -E "Live datanodes \([1-9][0-9]*\)" >/dev/null 2>&1; then
    ok=1
    break
  fi
  sleep 3
done
if [ "$ok" != 1 ]; then
  echo "ERROR: HDFS belum siap. Cek: docker compose logs namenode datanode"; exit 1
fi
nn hdfs dfsadmin -safemode wait

echo "== 3. Membuat folder dan upload dataset"
nn hdfs dfs -mkdir -p /raw /clean
nn hdfs dfs -put -f /dataset/kc_house_data.csv /raw/

echo "== 4. Mengatur hak akses"
nn hdfs dfs -chmod 755 /raw
nn hdfs dfs -chmod 644 /raw/kc_house_data.csv
nn hdfs dfs -chown spark /clean     
nn hdfs dfs -chmod 755 /clean

echo "== 5. Verifikasi"
nn hdfs dfs -ls /
nn hdfs dfs -ls -h /raw
nn hdfs dfs -du -h /raw
docker compose exec -T spark-worker python3 -c "import numpy; print('numpy', numpy.__version__)"
docker compose ps
echo "Selesai. NameNode UI: http://localhost:9870 | Spark Master UI: http://localhost:8080"
