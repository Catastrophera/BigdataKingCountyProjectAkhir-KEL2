import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import PolynomialExpansion, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CLEAN = "hdfs://namenode:8020/clean/kc_house"
OUT_DIR = os.environ.get("OUT_DIR", "/opt/output")
HASIL_05 = os.path.join(OUT_DIR, "05_scale_experiment.txt")
GRAFIK = os.path.join(OUT_DIR, "grafik")
os.makedirs(GRAFIK, exist_ok=True)
SEED = 42
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
            "waterfront", "view", "condition", "grade", "sqft_above",
            "house_age", "is_renovated", "lat", "long",
            "sqft_living15", "sqft_lot15"]
CLIP_COLS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "sqft_above",
             "lat", "long", "sqft_living15", "sqft_lot15"]
BIRU, ORANYE, ABU = "#2a6fbb", "#d9822b", "#6b7280"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})


def simpan(fig, nama):
    path = os.path.join(GRAFIK, nama)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("Tersimpan:", path)


spark = SparkSession.builder.appName("07_grafik").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
df = spark.read.parquet(CLEAN).withColumn("log_price", F.log("price"))

rows = (df.groupBy("grade").agg(F.avg("price").alias("rata"), F.count("*").alias("n"))
        .orderBy("grade").collect())
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar([str(r["grade"]) for r in rows], [r["rata"] / 1e6 for r in rows], color=BIRU)
ax.set_xlabel("Grade bangunan")
ax.set_ylabel("Rata-rata harga (juta USD)")
ax.set_title("Rata-rata harga rumah per grade bangunan")
ax.grid(axis="x", visible=False)
simpan(fig, "1_harga_per_grade.png")

rows = (df.withColumn("dekade", (F.floor(F.col("yr_built") / 10) * 10).cast("int"))
        .groupBy("dekade").agg(F.avg("price").alias("rata"),
                               F.expr("percentile_approx(price, 0.5)").alias("median"))
        .orderBy("dekade").collect())
fig, ax = plt.subplots(figsize=(6.5, 3.8))
x = [r["dekade"] for r in rows]
ax.plot(x, [r["rata"] / 1e3 for r in rows], marker="o", color=BIRU, label="Rata-rata")
ax.plot(x, [r["median"] / 1e3 for r in rows], marker="s", color=ORANYE, label="Median")
ax.set_xlabel("Dekade pembangunan")
ax.set_ylabel("Harga (ribu USD)")
ax.set_title("Harga rumah menurut dekade pembangunan")
ax.legend(frameon=False)
simpan(fig, "2_harga_per_dekade.png")

train, test = df.randomSplit([0.8, 0.2], seed=SEED)
bounds = train.approxQuantile(CLIP_COLS, [0.005, 0.995], 0.0)


def clip(d):
    for c, (lo, hi) in zip(CLIP_COLS, bounds):
        d = d.withColumn(c, F.greatest(F.least(F.col(c).cast("double"), F.lit(float(hi))),
                                       F.lit(float(lo))))
    return d


train, test = clip(train).cache(), clip(test).cache()


def pipeline(poly, reg):
    stages = [VectorAssembler(inputCols=FEATURES, outputCol="raw"),
              StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True)]
    if poly:
        stages.append(PolynomialExpansion(degree=3, inputCol="scaled", outputCol="poly"))
    stages.append(LinearRegression(featuresCol="poly" if poly else "scaled",
                                   labelCol="log_price", regParam=reg))
    return Pipeline(stages=stages)


fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
for ax, (nama, poly, reg, warna) in zip(axes, [("Linear (log_price)", False, 0.0, BIRU),
                                               ("Polinomial-3 (log_price)", True, 0.01, ORANYE)]):
    pred = pipeline(poly, reg).fit(train).transform(test).withColumn("pred_price", F.exp("prediction"))
    r2 = RegressionEvaluator(labelCol="price", predictionCol="pred_price",
                             metricName="r2").evaluate(pred)
    pts = pred.select("price", "pred_price").sample(False, 0.35, SEED).limit(1500).collect()
    ax.scatter([p["price"] / 1e3 for p in pts], [p["pred_price"] / 1e3 for p in pts],
               s=6, alpha=0.4, color=warna, linewidths=0)
    ax.plot([50, 4000], [50, 4000], color=ABU, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"{nama}\nR² uji = {r2:.3f}")
    ax.set_xlabel("Harga aktual (ribu USD, skala log)")
axes[0].set_ylabel("Harga prediksi (ribu USD, skala log)")
simpan(fig, "3_prediksi_vs_aktual.png")

if os.path.exists(HASIL_05):
    data = []
    pola = re.compile(r"^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+|-)\s+([\d.]+|-)\s*$")
    with open(HASIL_05, encoding="utf-8") as f:
        for line in f:
            m = pola.match(line)
            if m:
                data.append((int(m[2]),) + tuple(None if v == "-" else float(v) for v in m.groups()[2:]))
    if data:
        fig, ax = plt.subplots(figsize=(6.5, 3.9))
        for idx, (label, warna, mark) in enumerate([("Agregasi (groupBy)", ABU, "^"),
                                                    ("Linear Regression", BIRU, "o"),
                                                    ("Polinomial-3", ORANYE, "s")], start=1):
            titik = [(d[0], d[idx]) for d in data if d[idx] is not None]
            if titik:
                ax.plot(*zip(*titik), marker=mark, color=warna, label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Jumlah baris data latih (skala log)")
        ax.set_ylabel("Waktu (detik)")
        ax.set_title("Waktu pemrosesan terhadap ukuran data")
        ax.legend(frameon=False)
        simpan(fig, "4_waktu_vs_baris.png")
    else:
        print("Grafik 4 dilewati: tabel hasil tidak terbaca di", HASIL_05)
else:
    print("Grafik 4 dilewati: jalankan skrip 05 dulu (", HASIL_05, "tidak ada )")
spark.stop()
