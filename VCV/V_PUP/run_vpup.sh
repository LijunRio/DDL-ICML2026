#!/bin/bash

# ==================== Global Configuration Parameters ====================
# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Number of experiment runs
NUM_RUNS=1

# Model paths list
declare -a MODEL_PATHS=(
  "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-3B-Instruct"
  # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-7B-Instruct"
  # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-32B-Instruct"
  # "/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-72B-Instruct"
)

# Data paths
DATA_PATH="../data/BrainTumor_test_len_293.json"
TPE_RESULTS_DIR="../../DAPE/output_res2"
OUTPUT_BASE_DIR="./new_results_test"

# vllm_batch_generator.py 
BATCH_SIZE=32
TEMPERATURE=0.0
TOP_P=1.0
MAX_GEN_TOKENS=1024
MAX_TOKENS=4096
GPU_MEMORY_UTILIZATION=0.98
# IMAGE_PATH_FROM="/home/june/datasets/nova/images"
# IMAGE_PATH_TO="/home/june/datasets/nova/images"
IMAGE_PATH_FROM="/home/june/datasets/brain_tumor_dataset"
IMAGE_PATH_TO="/home/june/datasets/brain_tumor_dataset"

# ==================== Initialize: Find best prompt for each model ====================
declare -A MODEL_TO_PROMPT  # Associative array: model name -> prompt file

echo "Searching for optimal prompt for each model..."
for model_path in "${MODEL_PATHS[@]}"; do
  model_name=$(basename "$model_path")
  # Convert model name to directory format (e.g., Qwen2.5-VL-3B-Instruct -> qwen2.5-vl-3b)
  model_dir_name=$(echo "$model_name" | tr '[:upper:]' '[:lower:]' | sed 's/-instruct$//')
  
  # Find best prompt file in corresponding directory
  prompt_file=$(ls -t "$TPE_RESULTS_DIR/$model_dir_name"/prompt_best_dape_*.txt 2>/dev/null | head -1)
  if [ -f "$prompt_file" ]; then
    MODEL_TO_PROMPT["$model_name"]="$prompt_file"
    echo -e "${GREEN}✓${NC} $model_name: $prompt_file"
  else
    echo -e "${RED}✗${NC} $model_name: Prompt not found (search path: $TPE_RESULTS_DIR/$model_dir_name/)"
  fi
done

# ==================== Main program: Start testing ====================""

echo "=========================================="
echo "Start testing optimal prompts (repeat $NUM_RUNS times)"
echo "   Total ${#MODEL_PATHS[@]} models"
echo "=========================================="

# Iterate each model and use its corresponding optimal prompt
for model_path in "${MODEL_PATHS[@]}"; do
    MODEL_NAME=$(basename "$model_path")
    mkdir -p ${OUTPUT_BASE_DIR}/${MODEL_NAME}
    
    # Get prompt file for this model
    prompt_file="${MODEL_TO_PROMPT[$MODEL_NAME]}"
    
    if [ -z "$prompt_file" ] || [ ! -f "$prompt_file" ]; then
        echo -e "${RED}Error: Model $MODEL_NAME has no corresponding prompt file${NC}"
        continue
    fi
    
    echo ""
    echo "Testing model: $MODEL_NAME"
    echo "   Prompt: $(basename $prompt_file)"
    echo "=========================================="
    
    # Read prompt content
    prompt_text=$(cat "$prompt_file")
    prompt_name=$(basename "$prompt_file" .txt)
    
    # Repeat NUM_RUNS times to ensure stability
    for run in $(seq 1 $NUM_RUNS); do
        output_file="${OUTPUT_BASE_DIR}/${MODEL_NAME}/${MODEL_NAME}_${prompt_name}_run${run}.json"
        
        echo "   [Run $run/$NUM_RUNS] Output: $(basename $output_file)"
        
        # Custom prompt
        python vllm_batch_generator.py \
            --prompt "$prompt_text" \
            --data-path "$DATA_PATH" \
            --model-path "$model_path" \
            --batch-size $BATCH_SIZE \
            --temperature $TEMPERATURE \
            --top-p $TOP_P \
            --max-gen-tokens $MAX_GEN_TOKENS \
            --max-tokens $MAX_TOKENS \
            --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
            --output-dir ${OUTPUT_BASE_DIR}/${MODEL_NAME} \
            --output-file "$output_file" \
            --image-path-from "$IMAGE_PATH_FROM" \
            --image-path-to "$IMAGE_PATH_TO" \
            --use-tta \
            --bbox-format pixel
        
        if [ $? -eq 0 ]; then
            echo -e "   ${GREEN}✓${NC} Run $run completed"
        else
            echo -e "   ${RED}✗${NC} Run $run failed"
        fi
    done
    
    echo -e "${GREEN}✓${NC} Completed all runs for model $MODEL_NAME"
done

echo ""
echo "=========================================="
echo -e "${GREEN}All model tests completed!${NC}"
echo "   Results saved in: ${OUTPUT_BASE_DIR}/"
echo "=========================================="