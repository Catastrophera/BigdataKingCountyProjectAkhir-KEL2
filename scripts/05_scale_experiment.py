"""Eksperimen skala data: waktu pemrosesan vs jumlah baris.
Data latih digandakan HANYA untuk mengukur waktu, bukan akurasi
(baris hasil duplikasi tidak menambah informasi baru)."""
import time

from pyspark.ml import Pipeline
from pyspark.ml.feature import PolynomialExpansion, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CLEAN = "hdfs://namenode:8020/clean/kc_house"
SEED = 42
FACTORS_LINEAR = [1, 5, 10, 25, 50]
FACTORS_POLY = [1, 5, 10]          # derajat 3 jauh lebih berat (968 fitur)
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
            "waterfront", "view", "condition", "grade", "sqft_above",
            "house_age", "is_renovated", "lat", "long",
            "sqft_living15", "sqft_lot15"]
CLIP_COLS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "sqft_above",
             "lat", "long", "sqft_living15", "sqft_lot15"]

spark = SparkSession.builder.appName("05_scale_experiment").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN).withColumn("log_price", F.log("price"))
train, _ = df.randomSplit([0.8, 0.2], seed=SEED)
bounds = train.approxQuantile(CLIP_COLS, [0.005, 0.995], 0.0)
for c, (lo, hi) in zip(CLIP_COLS, bounds):
    train = train.withColumn(c, F.greatest(F.least(F.col(c).cast("double"), F.lit(float(hi))),
                                           F.lit(float(lo))))
train = train.cache()
print(f"Data latih dasar: {train.count()} baris")


def scale(factor):
    return (train.withColumn("_r", F.explode(F.sequence(F.lit(1), F.lit(factor))))
            .drop("_r").repartition(4))


def pipeline(poly):
    stages = [VectorAssembler(inputCols=FEATURES, outputCol="raw"),
              StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True)]
    if poly:
        stages.append(PolynomialExpansion(degree=3, inputCol="scaled", outputCol="poly"))
    reg = 0.01 if poly else 0.0
    stages.append(LinearRegression(featuresCol="poly" if poly else "scaled",
                                   labelCol="log_price", regParam=reg))
    return Pipeline(stages=stages)


pipeline(False).fit(train)   # pemanasan
rows = []
for factor in sorted(set(FACTORS_LINEAR + FACTORS_POLY)):
    big = scale(factor)
    n = big.count()
    t0 = time.time()
    big.groupBy("zipcode").agg(F.avg("price")).collect()
    t_agg = time.time() - t0
    t_lin = t_poly = None
    if factor in FACTORS_LINEAR:
        t0 = time.time(); pipeline(False).fit(big); t_lin = time.time() - t0
    if factor in FACTORS_POLY:
        t0 = time.time(); pipeline(True).fit(big); t_poly = time.time() - t0
    rows.append((factor, n, t_agg, t_lin, t_poly))
    print(f"x{factor:<3} baris={n:<9} agregasi={t_agg:.2f}s  "
          f"linear={'-' if t_lin is None else f'{t_lin:.2f}s'}  "
          f"poli3={'-' if t_poly is None else f'{t_poly:.2f}s'}", flush=True)

print("\n=== HASIL EKSPERIMEN SKALA (detik) ===")
print(f"{'Faktor':>7}{'Baris':>10}{'Agregasi':>10}{'Linear':>9}{'Polinomial-3':>14}")
f = lambda v: "-" if v is None else f"{v:.2f}"
for fac, n, a, l, p in rows:
    print(f"{fac:>7}{n:>10}{a:>10.2f}{f(l):>9}{f(p):>14}")
spark.stop()
