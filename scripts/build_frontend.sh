#!/bin/bash

# Build script for the WASM frontend

set -e

echo "Building WASM frontend..."

# Build the frontend WASM package
cd frontend
wasm-pack build --target web --out-dir ../static/pkg --dev

# # Create symlink if it doesn't exist
# if [ ! -L "www/pkg" ]; then
#     echo "Creating symlink to pkg directory..."
#     ln -sf ../pkg www/pkg
# fi

cd ..

echo "Frontend build complete!"
echo "WASM files are available in frontend/pkg/"
echo "Frontend is served from frontend/www/"