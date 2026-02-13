#!/bin/bash
# LatentSync Modal Deployment Script
# Usage: ./modal_deploy.sh [command]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_step() {
    echo -e "${GREEN}▶ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✖ $1${NC}"
}

# Check if Modal is installed
check_modal() {
    if ! command -v modal &> /dev/null; then
        print_warning "Modal CLI not found. Installing..."
        pip install modal
    fi
}

# Setup Modal (authentication)
setup() {
    print_step "Setting up Modal..."
    check_modal
    modal setup
    print_step "Modal setup complete!"
}

# Deploy the app
deploy() {
    print_step "Deploying LatentSync to Modal..."
    check_modal
    modal deploy modal_app.py
    print_step "Deployment complete!"
}

# Download models to the volume
download_models() {
    print_step "Downloading models to Modal volume..."
    check_modal
    modal run modal_app.py::download_models
    print_step "Models downloaded!"
}

# Run inference
run_inference() {
    local video_path="${1:-assets/demo1_video.mp4}"
    local audio_path="${2:-assets/demo1_audio.wav}"
    local output_path="${3:-output.mp4}"
    local steps="${4:-20}"
    local guidance="${5:-1.5}"

    print_step "Running inference..."
    print_step "Video: $video_path"
    print_step "Audio: $audio_path"
    print_step "Output: $output_path"

    check_modal
    modal run modal_app.py \
        --video-path "$video_path" \
        --audio-path "$audio_path" \
        --output-path "$output_path" \
        --inference-steps "$steps" \
        --guidance-scale "$guidance"

    print_step "Inference complete! Output saved to: $output_path"
}

# Serve the app (for development/testing)
serve() {
    print_step "Serving LatentSync app..."
    check_modal
    modal serve modal_app.py
}

# Show help
show_help() {
    echo "LatentSync Modal Deployment Script"
    echo ""
    echo "Usage: ./modal_deploy.sh [command] [options]"
    echo ""
    echo "Commands:"
    echo "  setup              Setup Modal CLI (authentication)"
    echo "  deploy             Deploy the app to Modal"
    echo "  download           Download model checkpoints to Modal volume"
    echo "  run [v] [a] [o]    Run inference (video, audio, output paths)"
    echo "  serve              Serve the app for development"
    echo "  help               Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./modal_deploy.sh setup"
    echo "  ./modal_deploy.sh deploy"
    echo "  ./modal_deploy.sh download"
    echo "  ./modal_deploy.sh run assets/demo1_video.mp4 assets/demo1_audio.wav output.mp4"
    echo ""
    echo "Full workflow:"
    echo "  1. ./modal_deploy.sh setup      # One-time setup"
    echo "  2. ./modal_deploy.sh deploy     # Deploy to Modal"
    echo "  3. ./modal_deploy.sh download   # Download models (first time)"
    echo "  4. ./modal_deploy.sh run ...    # Run inference"
}

# Main command handler
case "${1:-help}" in
    setup)
        setup
        ;;
    deploy)
        deploy
        ;;
    download)
        download_models
        ;;
    run)
        run_inference "$2" "$3" "$4" "$5" "$6"
        ;;
    serve)
        serve
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        print_error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac
