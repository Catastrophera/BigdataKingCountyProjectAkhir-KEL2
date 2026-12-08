from pyspark.ml import Pipeline
from pyspark.ml.feature import PolynomialExpansion, StandardScaler, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

CLEAN = "hdfs://namenode:8020/clean/kc_house"
SEED = 42
TOLERANSI = [0.10, 0.20, 0.30]    
T_UTAMA = 0.20                     
MIN_N = 30                         
FEATURES = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
            "waterfront", "view", "condition", "grade", "sqft_above",
            "house_age", "is_renovated", "lat", "long",
            "sqft_living15", "sqft_lot15"]
CLIP_COLS = ["bedrooms", "bathrooms", "sqft_living", "sqft_lot", "sqft_above",
             "lat", "long", "sqft_living15", "sqft_lot15"]

FAKTOR = {
    "kamar tidur": "CAST(bedrooms AS INT)",
    "kamar mandi": "CAST(FLOOR(bathrooms) AS INT)",
    "grade": "CASE WHEN grade<=6 THEN '1: <=6' WHEN grade=7 THEN '2: 7' "
             "WHEN grade=8 THEN '3: 8' WHEN grade=9 THEN '4: 9' ELSE '5: >=10' END",
    "luas (sqft)": "CASE WHEN sqft_living<1000 THEN '1: <1000' WHEN sqft_living<2000 THEN '2: 1000-1999' "
                   "WHEN sqft_living<3000 THEN '3: 2000-2999' WHEN sqft_living<4000 THEN '4: 3000-3999' "
                   "ELSE '5: >=4000' END",
    "waterfront": "CASE WHEN waterfront=1 THEN 'ya' ELSE 'tidak' END",
    "view": "CAST(view AS INT)",
    "kondisi": "CAST(condition AS INT)",
    "jumlah lantai": "CAST(floors AS STRING)",
    "dekade bangun": "CASE WHEN yr_built<1950 THEN '1: <1950' WHEN yr_built<1980 THEN '2: 1950-1979' "
                     "WHEN yr_built<2000 THEN '3: 1980-1999' ELSE '4: >=2000' END",
}

spark = SparkSession.builder.appName("08_akurasi_rentang").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(CLEAN).withColumn("log_price", F.log("price"))
train, test = df.randomSplit([0.8, 0.2], seed=SEED)          # sama dengan skrip 04
bounds = train.approxQuantile(CLIP_COLS, [0.005, 0.995], 0.0)


def clip(d):
    for c, (lo, hi) in zip(CLIP_COLS, bounds):
        d = d.withColumn(c, F.greatest(F.least(F.col(c).cast("double"), F.lit(float(hi))),
                                       F.lit(float(lo))))
    return d


def tag(d):
    for k, e in FAKTOR.items():
        d = d.withColumn("g_" + k, F.expr(e).cast("string"))
    return d


train, test = clip(train), clip(test)
print(f"Data latih: {train.count()} | data uji: {test.count()}")


def pipeline(poly, reg):
    stages = [VectorAssembler(inputCols=FEATURES, outputCol="raw"),
              StandardScaler(inputCol="raw", outputCol="scaled", withMean=True, withStd=True)]
    if poly:
        stages.append(PolynomialExpansion(degree=3, inputCol="scaled", outputCol="poly"))
    stages.append(LinearRegression(featuresCol="poly" if poly else "scaled",
                                   labelCol="log_price", regParam=reg))
    return Pipeline(stages=stages)


METODE = [("Linear", False, 0.0), ("Polinomial-3", True, 0.01)]
preds = {}
for nama, poly, reg in METODE:
    p = (tag(pipeline(poly, reg).fit(train).transform(test))
         .withColumn("pred", F.exp("prediction"))
         .withColumn("ape", F.abs(F.col("pred") - F.col("price")) / F.col("price")))
    for t in TOLERANSI:
        p = p.withColumn(f"hit_{int(t * 100)}", (F.col("ape") <= t).cast("int"))
    preds[nama] = p.cache()
    p.count()

print("\n=== 1. AKURASI KESELURUHAN (data uji) ===")
print("Akurat = |prediksi - harga aktual| <= toleransi x harga aktual")
for t in TOLERANSI:
    print(f"  Contoh T={int(t * 100)}%: harga aktual 70.000 -> akurat jika prediksi "
          f"{70000 * (1 - t):,.0f} s/d {70000 * (1 + t):,.0f}")
head = f"{'Metode':<14}{'n':>7}" + "".join(f"{'akurat@' + str(int(t * 100)) + '%':>12}" for t in TOLERANSI) \
       + f"{'median APE':>12}"
print(head)
print("-" * len(head))
for nama, _, _ in METODE:
    aggs = [F.count("*").alias("n")] + \
           [F.avg(f"hit_{int(t * 100)}").alias(f"h{int(t * 100)}") for t in TOLERANSI] + \
           [F.expr("percentile_approx(ape, 0.5)").alias("med")]
    r = preds[nama].agg(*aggs).first()
    print(f"{nama:<14}{r['n']:>7}" + "".join(f"{r['h' + str(int(t * 100))] * 100:>11.1f}%" for t in TOLERANSI)
          + f"{r['med'] * 100:>11.1f}%")

tr = tag(train)
kolom_hit = f"hit_{int(T_UTAMA * 100)}"
print(f"\n=== 2. AKURASI PER FAKTOR (toleransi ±{int(T_UTAMA * 100)}%) DAN HARGA ACUAN DATASET ===")
print("Harga acuan = persentil 25 / median / persentil 75 harga rumah sejenis di data latih.")
print("Tanda * = jumlah data uji grup < %d, hasil kurang andal." % MIN_N)
for faktor in FAKTOR:
    g = "g_" + faktor
    acuan = {r[g]: r for r in tr.groupBy(g).agg(
        F.expr("percentile_approx(price, 0.25)").alias("p25"),
        F.expr("percentile_approx(price, 0.5)").alias("p50"),
        F.expr("percentile_approx(price, 0.75)").alias("p75")).collect()}
    hasil = {nama: {r[g]: r for r in preds[nama].groupBy(g).agg(
        F.count("*").alias("n"), F.avg(kolom_hit).alias("acc")).collect()}
        for nama, _, _ in METODE}
    print(f"\n-- Faktor: {faktor}")
    head = f"{'grup':<16}{'n uji':>7}{'acuan P25':>11}{'median':>10}{'P75':>10}" + \
           "".join(f"{'akurat ' + n:>20}" for n, _, _ in METODE)
    print(head)
    for grup in sorted(hasil["Linear"]):
        a, n = acuan[grup], hasil["Linear"][grup]["n"]
        flag = "*" if n < MIN_N else " "
        print(f"{grup:<16}{n:>6}{flag}{a['p25']:>11,.0f}{a['p50']:>10,.0f}{a['p75']:>10,.0f}" +
              "".join(f"{hasil[nm][grup]['acc'] * 100:>19.1f}%" for nm, _, _ in METODE))
spark.stop()
