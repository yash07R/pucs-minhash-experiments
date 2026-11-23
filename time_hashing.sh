#!/bin/bash
# Hashing time (ms per vector, 1 thread): 10,000 vectors, L=512, seed 42.
# PUCS-sorted = pucs_hasher_sorted (early stopping, max_arrivals=100); PUCS-plain = pucs_sequential.
N=10000; L=512; SEED=42; K=100
TIMEFORMAT=%R
printf "%-14s %12s %12s %12s %12s   (ms per vector)\n" dataset PUCS-sorted PUCS-plain CWS Chum
for d in chembl_binary surechembl zinc deeplab; do
  t=$( { time ./pucs_hasher_sorted ${d}_${N}.bin $L $K $SEED > /dev/null 2> /dev/null; } 2>&1 )
  row="$(awk -v t="$t" -v n=$N 'BEGIN{printf "%12.2f", t*1000/n}')"
  for e in pucs cws chum; do
    t=$( { time ./${e}_sequential ${d}_${N}.bin $L $SEED > /dev/null 2> /dev/null; } 2>&1 )
    row="$row $(awk -v t="$t" -v n=$N 'BEGIN{printf "%12.2f", t*1000/n}')"
  done
  printf "%-14s %s\n" $d "$row"
done
