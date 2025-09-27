#!/bin/bash

# Build script for the WASM frontend

set -e

echo "Running Server..."

cargo run --release --features cuda &