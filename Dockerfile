# Imagen base RAPIDS con Python 3.9 y CUDA 11.2
FROM rapidsai/rapidsai:23.08a-cuda11.2.2-py3.9

USER root

# Instalar Java 17 para PySpark
RUN apt-get update && apt-get install -y openjdk-17-jre-headless && rm -rf /var/lib/apt/lists/*
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="$JAVA_HOME/bin:$PATH"

WORKDIR /app

# Copiar tus archivos de proyecto
COPY . .

# Instalar dependencias adicionales con pip (si necesitás)
RUN pip install --no-cache-dir -r requirements.txt

# Variables para CUDA (solo por seguridad)
ENV NUMBA_CUDA_HOME=/usr/local/cuda
ENV NUMBA_CUDA_NVVM=/usr/local/cuda/nvvm/lib64/libnvvm.so
ENV NUMBA_CUDA_DRIVER=/usr/lib/x86_64-linux-gnu/libcuda.so

CMD ["/bin/bash"]
