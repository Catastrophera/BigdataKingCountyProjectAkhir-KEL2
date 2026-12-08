from pyspark.sql import SparkSession
from pyspark.sql import functions as F

RAW = "hdfs://namenode:8020/raw/kc_house_data.csv"
CLEAN = "hdfs://namenode:8020/clean/kc_house"

spark = SparkSession.builder.appName("02_cleaning").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("\n=== 1. SKEMA DATA MENTAH ===")
raw = spark.read.csv(RAW, header=True, inferSchema=True)
raw.printSchema()
n_raw = raw.count()
print(f"Jumlah baris: {n_raw} | jumlah kolom: {len(raw.columns)}")

print("\n=== 2. NILAI KOSONG PER KOLOM ===")
raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]) \
   .show(vertical=True)

print("=== 3. DATA ANOMALI ===")
rules = {
    "price <= 0": F.col("price") <= 0,
    "bedrooms == 0": F.col("bedrooms") == 0,
    "bathrooms == 0": F.col("bathrooms") == 0,
    "sqft_living <= 0": F.col("sqft_living") <= 0,
}
for label, cond in rules.items():
    print(f"{label:<18}: {raw.filter(cond).count()} baris")

dedup = raw.dropna().dropDuplicates()
n_dedup = dedup.count()
clean = dedup.filter(
    (F.col("price") > 0) & (F.col("bedrooms") > 0) &
    (F.col("bathrooms") > 0) & (F.col("sqft_living") > 0)
)

sale_year = F.substring(F.col("date").cast("string"), 1, 4).cast("int")
clean = (clean
         .withColumn("sale_year", sale_year)
         .withColumn("house_age", F.greatest(sale_year - F.col("yr_built"), F.lit(0)))
         .withColumn("is_renovated", (F.col("yr_renovated") > 0).cast("int")))

clean.write.mode("overwrite").parquet(CLEAN)
saved = spark.read.parquet(CLEAN)
n_clean = saved.count()

print("\n=== 4. RINGKASAN ===")
print(f"Baris mentah              : {n_raw}")
print(f"Setelah dropna + duplikat : {n_dedup}")
print(f"Baris bersih (Parquet)    : {n_clean}")
print(f"Baris dibuang             : {n_raw - n_clean}")
print(f"Tersimpan di              : {CLEAN}")
saved.show(5)
spark.stop()
