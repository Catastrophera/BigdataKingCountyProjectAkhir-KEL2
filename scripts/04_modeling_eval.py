import statistics
import time

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import PolynomialExpansion, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CLEAN = "hdfs://namenode:8020/clean/kc_house"
SEED = 42
REG_GRID = [0.0, 0.001, 0.01, 0.1, 1.0]
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
            "waterfront", "view", "condition", "grade", "sqft_above",
            "house_age", "is_renovated", "lat", "long",
            "sqft_living15", "sqft_lot15"]
assert len(FEATURES) == 16
CLIP_COLS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "sqft_above",
             "lat", "long", "sqft_living15", "sqft_lot15"]
CLIP_Q = [0.005, 0.995]

spark = SparkSession.builder.appName("04_modeling_eval").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN).withColumn("log_price", F.log("price"))
train, test = df.randomSplit([0.8, 0.2], seed=SEED)
bounds = train.approxQuantile(CLIP_COLS, CLIP_Q, 0.0)   


def clip(data):
    for c, (low, high) in zip(CLIP_COLS, bounds):
        data = data.withColumn(c, F.greatest(F.least(F.col(c).cast("double"), F.lit(float(high))),
                                             F.lit(float(low))))
    return data


train = clip(train).cache()
test = clip(test).cache()
print("Batas pemangkasan:", {c: tuple(b) for c, b in zip(CLIP_COLS, bounds)})
print(f"Data latih: {train.count()} | data uji: {test.count()} | fitur: {len(FEATURES)}")


def build(poly, label, reg=0.0):
    stages = [
        VectorAssembler(inputCols=FEATURES, outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True),
    ]
    if poly:
        stages.append(PolynomialExpansion(degree=3, inputCol="scaled", outputCol="poly"))
    lr = LinearRegression(featuresCol="poly" if poly else "scaled",
                          labelCol=label, regParam=reg)
    return Pipeline(stages=stages + [lr]), lr


def to_price(pred, label):
    """Kembalikan prediksi log ke skala dolar."""
    if label == "log_price":
        return pred.withColumn("prediction", F.exp("prediction"))
    return pred


def metric(pred, name):
    return RegressionEvaluator(labelCol="price", metricName=name).evaluate(pred)


build(False, "price")[0].fit(train)   

rows = []
for label in ["price", "log_price"]:
    for poly in [False, True]:
        name = ("Polinomial-3" if poly else "Linear") + f" ({label})"
        print(f"Memproses {name} ...", flush=True)

        pipe, lr = build(poly, label)
        grid = ParamGridBuilder().addGrid(lr.regParam, REG_GRID).build()
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grid, numFolds=3, seed=SEED,
                            evaluator=RegressionEvaluator(labelCol=label, metricName="rmse"))
        t0 = time.time()
        cv_model = cv.fit(train)
        t_tune = time.time() - t0
        scores = cv_model.avgMetrics
        best = REG_GRID[scores.index(min(scores))]
        print("  RMSE CV per regParam:",
              {r: round(float(v), 4) for r, v in zip(REG_GRID, scores)})

        fit_times, pred_times = [], []
        for _ in range(3):
            t0 = time.time()
            model = build(poly, label, best)[0].fit(train)
            fit_times.append(time.time() - t0)
            t0 = time.time()
            model.transform(test).agg(F.sum("prediction")).collect()
            pred_times.append(time.time() - t0)

        p_test = to_price(model.transform(test), label)
        p_train = to_price(model.transform(train), label)
        rows.append((name, best,
                     metric(p_test, "rmse"), metric(p_test, "mae"), metric(p_test, "r2"),
                     metric(p_train, "r2"), t_tune,
                     statistics.median(fit_times), statistics.median(pred_times)))

print("\n=== HASIL (RMSE, MAE, R2 dalam skala harga asli, USD) ===")
header = f"{'Model':<26}{'regParam':>9}{'RMSE':>12}{'MAE':>12}{'R2 uji':>9}" \
         f"{'R2 latih':>10}{'tuning(s)':>11}{'latih(s)':>10}{'pred(s)':>9}"
print(header)
print("-" * len(header))
for n, reg, rmse, mae, r2, r2tr, tt, tf, tp in rows:
    print(f"{n:<26}{reg:>9}{rmse:>12,.0f}{mae:>12,.0f}{r2:>9.4f}"
          f"{r2tr:>10.4f}{tt:>11.1f}{tf:>10.2f}{tp:>9.2f}")
spark.stop()
