# ggml-rpc-server (CPU backend) for x86-64 cluster nodes. Holds a slice of
# Kimi K3's routed-expert tensors in RAM and runs their FFN locally, so only
# activations cross the (1-2.5 GbE) LAN. Must be built from the SAME llama.cpp
# commit as the llama-server that talks to it: the RPC protocol is not
# versioned across commits. Built from the same fork commit (LLAMA_REPO,
# LLAMA_SHA in versions.env) as the Spark image, so both sides run identical
# llama.cpp sources.
ARG UBUNTU_VERSION=24.04

FROM docker.io/ubuntu:${UBUNTU_VERSION} AS build
ARG LLAMA_REPO=https://github.com/xerootg/llama.cpp
ARG LLAMA_SHA
# the prebuilt web UI matching LLAMA_SHA (see versions.env); without it cmake resolves "latest"
ARG LLAMA_BUILD_TAG
ENV HF_UI_VERSION=${LLAMA_BUILD_TAG}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git build-essential cmake ninja-build libcurl4-openssl-dev ca-certificates \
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
      -DGGML_RPC=ON \
      -DGGML_BACKEND_DL=ON \
      -DGGML_CPU_ALL_VARIANTS=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON \
      -DLLAMA_CURL=ON \
    && cmake --build build -j "$(nproc)" \
    && mkdir -p /opt/llama \
    && find build -name '*.so*' -exec cp -a {} /opt/llama/ \; \
    && cp build/bin/ggml-rpc-server build/bin/llama-bench build/bin/llama-cli /opt/llama/ \
    && echo "${LLAMA_SHA}" > /opt/llama/LLAMA_SHA \
    && LD_LIBRARY_PATH=/opt/llama ldd /opt/llama/ggml-rpc-server | (! grep 'not found') \
    && (LD_LIBRARY_PATH=/opt/llama /opt/llama/llama-cli --list-devices 2>&1 || true) | tail -n 30

FROM docker.io/ubuntu:${UBUNTU_VERSION}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libcurl4t64 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/llama /opt/llama
# ggml finds libggml-<backend>.so next to the executable (GGML_BACKEND_PATH
# would name ONE library file, not a directory), so binaries and libraries
# share /opt/llama.
ENV LD_LIBRARY_PATH=/opt/llama PATH=/opt/llama:$PATH
WORKDIR /opt/llama
ENTRYPOINT ["/opt/llama/ggml-rpc-server"]
