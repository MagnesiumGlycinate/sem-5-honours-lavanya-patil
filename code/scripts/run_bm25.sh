#!/bin/bash
# Part 2 BM25: dump BRIGHT examples (lattice env), then search Pyserini prebuilt BRIGHT indexes (pyserini env).
source /scratch2/lavanya.patil/lattice_trees/env.sh
cd $LT/scripts
CUDA_VISIBLE_DEVICES= /scratch2/lavanya.patil/.conda/envs/lattice/bin/python dump_examples.py biology robotics theoremqa_theorems 2>&1 | grep -v -i -E "warn|Generating|Downloading"
E=/scratch2/lavanya.patil/.conda/envs/pyserini
export JAVA_HOME=$E/lib/jvm JVM_PATH=$E/lib/jvm/lib/server/libjvm.so PATH=$E/bin:$PATH
$E/bin/java -version 2>&1 | head -1 > $LT/versions/java_pyserini.txt
$E/bin/pip freeze 2>/dev/null | grep -i -E "pyserini|pyjnius" > $LT/versions/pyserini_versions.txt
CUDA_VISIBLE_DEVICES= $E/bin/python -I bm25_pyserini.py biology robotics theoremqa_theorems 2>&1 | grep -v -E "WARNING|^\s*$"
echo BM25_DONE
