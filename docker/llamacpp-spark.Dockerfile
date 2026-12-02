# llama.cpp for the NVIDIA DGX Spark (GB10, sm_121, aarch64) and the node-B
# (node-B GPU, sm_90, aarch64) with the RPC backend enabled, so llama-server can
# push expert tensors to ggml-rpc-server workers on other cluster nodes.
#
# Mirrors upstream .devops/cuda.Dockerfile (GGML_BACKEND_DL) with a CUDA 13
# base, sm_90 + sm_121, and -DGGML_RPC=ON. The CPU backend is built for the
# features both boxes have (Cortex-X925/A725 and Neoverse V2: Armv9-A, SVE2,
# I8MM, BF16, dotprod, FP16; no SME) instead of GGML_CPU_ALL_VARIANTS: the
# armv9.2+sme variant does not compile with Ubuntu 24.04's gcc 13 ("invalid
# feature modifier 'sme'") and neither box needs it. The CPU kernels matter
# less since the expert matmuls moved to the GPU (patch 0003) but still run
# the slot lookups and anything the scheduler keeps on the host.
#
# LLAMA_SHA is a commit of our fork (LLAMA_REPO, see versions.env): upstream
# plus the expert store, exact batching and the rest of the former patches/
# stack as commits. Nothing is applied at build time any more.
ARG CUDA_VERSION=13.0.1
ARG UBUNTU_VERSION=24.04

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build
ARG LLAMA_REPO=https://github.com/xerootg/llama.cpp
ARG LLAMA_SHA
# the prebuilt web UI matching LLAMA_SHA (see versions.env); without it cmake resolves "latest"
ARG LLAMA_BUILD_TAG
ENV HF_UI_VERSION=${LLAMA_BUILD_TAG}
ARG CUDA_ARCH=90;121
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git build-essential cmake ninja-build libcurl4-openssl-dev liburing-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# FORK_TOKEN (BuildKit secret, optional) lets the build read a private fork; absent, the fetch is anonymous.
RUN --mount=type=secret,id=fork_token,required=false \
    tok=$(cat /run/secrets/fork_token 2>/dev/null || true); auth=""; [ -n "$tok" ] && auth="http.extraheader=Authorization: Basic $(printf 'x-access-token:%s' "$tok" | base64 | tr -d '\n')"; \
    git init -q . && git remote add origin "${LLAMA_REPO}" \
    && git ${auth:+-c "$auth"} fetch -q --depth 1 origin "${LLAMA_SHA}" && git checkout -q FETCH_HEAD \
    && git log -1 --format='%H %s'
RUN cmake -B build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DGGML_RPC=ON \
      -DGGML_BACKEND_DL=ON \
      -DGGML_CPU_ALL_VARIANTS=OFF \
      -DGGML_CPU_ARM_ARCH=armv9-a+dotprod+fp16+sve+sve2+i8mm+bf16 \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON \
      -DLLAMA_CURL=ON \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build -j "$(nproc)" \
    && mkdir -p /opt/llama \
    && find build -name '*.so*' -exec cp -a {} /opt/llama/ \; \
    && cp build/bin/llama-server build/bin/llama-cli build/bin/llama-bench \
          build/bin/llama-gguf-split build/bin/ggml-rpc-server /opt/llama/ \
    && echo "${LLAMA_SHA}" > /opt/llama/LLAMA_SHA \
    && LD_LIBRARY_PATH=/opt/llama ldd /opt/llama/llama-server | (! grep 'not found') \
    && (LD_LIBRARY_PATH=/opt/llama /opt/llama/llama-cli --list-devices 2>&1 || true) | tail -n 30

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libcurl4 libgomp1 liburing2 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/llama /opt/llama
# ggml finds libggml-<backend>.so next to the executable (GGML_BACKEND_PATH
# would name ONE library file, not a directory), so binaries and libraries
# share /opt/llama.
ENV LD_LIBRARY_PATH=/opt/llama PATH=/opt/llama:$PATH
WORKDIR /opt/llama
ENTRYPOINT ["/opt/llama/llama-server"]
