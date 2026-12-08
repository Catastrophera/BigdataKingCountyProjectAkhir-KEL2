FROM apache/spark:3.5.4-java17-python3
# numpy wajib untuk pyspark.ml; matplotlib untuk skrip grafik (07). Master dan worker memakai image yang sama
USER root
RUN pip3 install --no-cache-dir "numpy<2" matplotlib
USER spark
