#!/bin/bash

ITERATIONS=3
DATA_PATH="./data/dev_btd_100.json"
IMAGE_PATH_FROM="/home/june/datasets/brain_tumor_dataset"
IMAGE_PATH_TO="/home/june/datasets/brain_tumor_dataset"
API_KEY="You-API-Key" # Openrouter / or other platform you prefer

BASE_OUTPUT_DIR="./output_res2"
declare -a MODEL_PATHS=(
    "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-3B-Instruct"
    # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-7B-Instruct"
    # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-32B-Instruct"
    # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-72B-Instruct"
)

while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--iterations) ITERATIONS="$2"; shift 2 ;;
        -k|--api-key) API_KEY="$2"; shift 2 ;;
        -d|--data) DATA_PATH="$2"; shift 2 ;;
        --image-path-from) IMAGE_PATH_FROM="$2"; shift 2 ;;
        --image-path-to) IMAGE_PATH_TO="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash dape_gen.sh [options]"
            echo ""
            echo "Options:"
            echo "  -n, --iterations NUM     Number of iterations"
            echo "  -k, --api-key KEY        API key"
            echo "  -d, --data PATH          Dataset path"
            echo "  --image-path-from PATH   Image path replacement source"
            echo "  --image-path-to PATH     Image path replacement target"
            echo "  -h, --help               Show help"
            echo ""
            echo "Current default values:"
            echo "  iterations:       $ITERATIONS"
            echo "  data:             $DATA_PATH"
            echo "  image-path-from:  $IMAGE_PATH_FROM"
            echo "  image-path-to:    $IMAGE_PATH_TO"
            exit 0 ;;
        *) echo "❌ Unknown option: $1"; exit 1 ;;
    esac
done

normalize_model_name() {
    basename "$1" | sed 's/-Instruct$//' | tr '[:upper:]' '[:lower:]'
}


# Start processing
echo "Iterations: $ITERATIONS | Number of models: ${#MODEL_PATHS[@]}"
echo ""

SUCCESS=0
FAILED=0

for model_path in "${MODEL_PATHS[@]}"; do
    model_name=$(basename "$model_path")
    normalized_name=$(normalize_model_name "$model_path")
    output_dir="${BASE_OUTPUT_DIR}/${normalized_name}"
    
    echo "🔄 Processing $model_name ..."
    
    cmd="python run_dape.py -n $ITERATIONS --output-dir $output_dir --model-path $model_path"
    [ -n "$API_KEY" ] && cmd="$cmd --api-key $API_KEY"
    [ -n "$DATA_PATH" ] && cmd="$cmd --data $DATA_PATH"
    [ -n "$IMAGE_PATH_FROM" ] && cmd="$cmd --image-path-from $IMAGE_PATH_FROM"
    [ -n "$IMAGE_PATH_TO" ] && cmd="$cmd --image-path-to $IMAGE_PATH_TO"
    
    # Execute
    if eval "$cmd"; then
        echo "✅ Completed: $model_name"
        ((SUCCESS++))
    else
        echo "❌ Failed: $model_name"
        ((FAILED++))
    fi
    
    echo ""
done

# Summary
echo "========================================"
echo "📊 Statistics: Success $SUCCESS | Failed $FAILED"
echo "📁 Output directory: $BASE_OUTPUT_DIR"
echo "========================================"

[ $FAILED -eq 0 ] && exit 0 || exit 1
