#!/bin/sh
# Builds the splitter's CPU engine twice: with fused multiply-add (newer
# browsers) and without. Needs Rust with the wasm32-unknown-unknown target.
cd "$(dirname "$0")" || exit 1
base="-C link-arg=--import-memory -C link-arg=--max-memory=1073741824 -C link-arg=--export=__stack_pointer -C link-arg=--export=__heap_base -C link-arg=-zstack-size=65536 -C link-arg=--stack-first"
build() {
  RUSTFLAGS="-C target-feature=$1 $base" cargo build --release --target wasm32-unknown-unknown --target-dir "$3" --offline || exit 1
  cp "$3/wasm32-unknown-unknown/release/engine.wasm" "../src/split/$2.wasm"
}
target="${TARGET_DIR:-target}"
build +simd128,+relaxed-simd engine-fma "$target/fma"
build +simd128 engine "$target/plain"
ls -l ../src/split/*.wasm
