from pyspark.ml import Pipeline
from pyspark.ml.feature import PolynomialExpansion, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CLEAN = "hdfs://namenode:8020/clean/kc_house"
SEED = 42
LOW_Q, HIGH_Q = 0.10, 0.90          # rentang 80%
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
            "waterfront", "view", "condition", "grade", "sqft_above",
            "house_age", "is_renovated", "lat", "long",
            "sqft_living15", "sqft_lot15"]
CLIP_COLS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "sqft_above",
             "lat", "long", "sqft_living15", "sqft_lot15"]

spark = SparkSession.builder.appName("06_prediction_range").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN).withColumn("log_price", F.log("price"))
train, test = df.randomSplit([0.8, 0.2], seed=SEED)          
bounds = train.approxQuantile(CLIP_COLS, [0.005, 0.995], 0.0)


def clip(d):
    for c, (lo, hi) in zip(CLIP_COLS, bounds):
        d = d.withColumn(c, F.greatest(F.least(F.col(c).cast("double"), F.lit(float(hi))),
                                       F.lit(float(lo))))
    return d


train, test = clip(train), clip(test)
fit, calib = train.randomSplit([0.75, 0.25], seed=SEED)
for d in (fit, calib, test):
    d.cache()
print(f"fit: {fit.count()} | kalibrasi: {calib.count()} | uji: {test.count()}")


def pipeline(poly, reg):
    stages = [VectorAssembler(inputCols=FEATURES, outputCol="raw"),
              StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True)]
    if poly:
        stages.append(PolynomialExpansion(degree=3, inputCol="scaled", outputCol="poly"))
    stages.append(LinearRegression(featuresCol="poly" if poly else "scaled",
                                   labelCol="log_price", regParam=reg))
    return Pipeline(stages=stages)


summary = []
for name, poly, reg in [("Linear (log_price)", False, 0.0),
                        ("Polinomial-3 (log_price)", True, 0.01)]:
    model = pipeline(poly, reg).fit(fit)
    res = model.transform(calib).withColumn("res", F.col("log_price") - F.col("prediction"))
    q_lo, q_hi = res.approxQuantile("res", [LOW_Q, HIGH_Q], 0.001)

    out = (model.transform(test)
           .withColumn("pred_price", F.exp("prediction"))
           .withColumn("batas_bawah", F.exp(F.col("prediction") + F.lit(q_lo)))
           .withColumn("batas_atas", F.exp(F.col("prediction") + F.lit(q_hi)))
           .withColumn("di_dalam", ((F.col("price") >= F.col("batas_bawah")) &
                                    (F.col("price") <= F.col("batas_atas"))).cast("int"))
           .cache())
    stat = out.agg(F.avg("di_dalam").alias("cov"),
                   F.avg(F.col("batas_atas") - F.col("batas_bawah")).alias("lebar"),
                   F.avg((F.col("batas_atas") - F.col("batas_bawah")) / F.col("pred_price")).alias("lebar_rel")
                   ).first()
    summary.append((name, q_lo, q_hi, stat["cov"], stat["lebar"], stat["lebar_rel"]))

    print(f"\n=== {name}: contoh 10 rumah di data uji ===")
    (out.select(F.col("id"), F.round("price").alias("harga_aktual"),
                F.round("pred_price").alias("prediksi"),
                F.round("batas_bawah").alias("bawah_80"),
                F.round("batas_atas").alias("atas_80"),
                F.col("di_dalam"))
        .orderBy("id").show(10, truncate=False))

print("\n=== RINGKASAN RENTANG PREDIKSI 80% ===")
print(f"{'Model':<26}{'kuantil10':>10}{'kuantil90':>10}{'coverage uji':>14}"
      f"{'lebar rata2 (USD)':>19}{'lebar / prediksi':>18}")
for n, lo, hi, cov, w, wr in summary:
    print(f"{n:<26}{lo:>10.3f}{hi:>10.3f}{cov * 100:>13.1f}%{w:>19,.0f}{wr * 100:>17.0f}%")
print("\nCoverage target = 80%. Jauh di bawah target berarti rentang terlalu optimistis.")
spark.stop()
