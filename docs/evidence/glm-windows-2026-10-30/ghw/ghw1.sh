#!/bin/bash
cd ~/kf/win
./ghw-leg.sh A bench ""
./ghw-leg.sh N nsys ""
./ghw-leg.sh B bench "GGML_CUDA_FUSE_GDN_STATE_MULTI=1"
./ghw-leg.sh C bench "GGML_CUDA_FUSE_GDN_STATE_MULTI=1 LLAMA_EXPERT_STORE_SPLIT_LATE=1"
./ghw-leg.sh D bench "GGML_CUDA_FUSE_GDN_STATE_MULTI=1 LLAMA_EXPERT_STORE_SPLIT_LATE=1 LLAMA_EXPERT_STORE_HBM_MIB=48000"
./ghw-leg.sh A2 bench ""
echo GHW1-DONE
