import re
import json
from typing import List

def parse_boxes_from_output(text):
    if not text or text.strip() == "":
        return [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]
    results = []
    cleaned_text = re.sub(r'<[^>]*>', '', text)
    cleaned_text = re.sub(r'```json\s*', '', cleaned_text)
    cleaned_text = re.sub(r'```\s*$', '', cleaned_text)
    cleaned_text = cleaned_text.strip()
    try:
        json_data = json.loads(cleaned_text)
        if isinstance(json_data, list):
            for item in json_data:
                if isinstance(item, dict) and "bbox_2d" in item and "label" in item:
                    results.append({"label": item["label"], "bbox_2d": item["bbox_2d"]})
        if results:
            return results
    except Exception:
        try:
            json_data = json.loads(cleaned_text.replace("'", '"'))
            if isinstance(json_data, list):
                for item in json_data:
                    if isinstance(item, dict) and "bbox_2d" in item and "label" in item:
                        results.append({"label": item["label"], "bbox_2d": item["bbox_2d"]})
            if results:
                return results
        except Exception:
            pass

    pattern = r'"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\][^}]*"label"\s*:\s*"([^"]+)"'
    matches = re.findall(pattern, text)
    for bbox_str, label in matches:
        try:
            bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
            if len(bbox_2d) == 4:
                results.append({"label": label, "bbox_2d": bbox_2d})
        except Exception:
            continue

    pattern2 = r'"label"\s*:\s*"([^"]+)"[^}]*"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\]'
    matches2 = re.findall(pattern2, text)
    for label, bbox_str in matches2:
        try:
            bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
            if len(bbox_2d) == 4:
                results.append({"label": label, "bbox_2d": bbox_2d})
        except Exception:
            continue

    return results if results else [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]

def parse_ground_truth(label_str: str) -> List[List[int]]:

    try:
        boxes = json.loads(label_str)
        if isinstance(boxes, list) and len(boxes) > 0:
            return boxes
        return []
    except:
        return []

