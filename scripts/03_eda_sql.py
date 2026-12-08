from pyspark.sql import SparkSession

CLEAN = "hdfs://namenode:8020/clean/kc_house"

spark = SparkSession.builder.appName("03_eda_sql").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
spark.read.parquet(CLEAN).createOrReplaceTempView("house")

queries = {
    "1. Rata-rata harga per grade bangunan": """
        SELECT grade, COUNT(*) AS jumlah, ROUND(AVG(price)) AS rata_harga
        FROM house GROUP BY grade ORDER BY grade""",
    "2. Waterfront vs non-waterfront": """
        SELECT CASE WHEN waterfront = 1 THEN 'Waterfront'
                    ELSE 'Non-waterfront' END AS kategori,
               COUNT(*) AS jumlah,
               ROUND(AVG(price)) AS rata_harga,
               ROUND(AVG(sqft_living)) AS rata_luas_sqft,
               ROUND(SUM(price) / SUM(sqft_living), 2) AS harga_per_sqft
        FROM house GROUP BY waterfront ORDER BY waterfront DESC""",
    "3. Harga per dekade pembangunan": """
        SELECT CAST(FLOOR(yr_built / 10) * 10 AS INT) AS dekade,
               COUNT(*) AS jumlah,
               ROUND(AVG(price)) AS rata_harga,
               percentile_approx(price, 0.5) AS median_harga
        FROM house GROUP BY 1 ORDER BY 1""",
}

for title, sql in queries.items():
    print(f"\n=== {title} ===")
    spark.sql(sql).show(30, truncate=False)

spark.stop()
