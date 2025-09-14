from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image
import io
import numpy as np
import cv2
import math
import json
from typing import Optional, Dict, Any, List
from datetime import datetime
from ultralytics import YOLO
import os
from pathlib import Path

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_directories():
    """Создает необходимые директории"""
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("processed", exist_ok=True)
    os.makedirs("results", exist_ok=True)


app = FastAPI(title="Advanced Car Diagnostic Service")

DET_CONF_THR = 0.21
IOU_PART_ASSIGN_THR = 0.05

DAMAGE_CLASS_WEIGHTS = {
    "crash": 1.0, "glass shatter": 0.9, "tire flat": 0.9, "dislocated part": 0.9, "lamp broken": 0.8,
    "dent": 0.75, "crack": 0.65, "rub": 0.55,
    "scratch": 0.5, "rust": 0.45,
}

PART_IMPORTANCE = {
    "front_glass": 1.0, "front_light": 0.9, "hood": 0.8, "front_bumper": 0.9,
    "back_light": 0.8, "back_bumper": 0.8, "front_door": 0.7, "back_door": 0.7, "back_glass": 0.8,
    "background": 0.0
}

try:
    seg_model = YOLO("./best_segmentation.pt")
    det_model = YOLO("./best.pt")
    print("✅ Модели успешно загружены")
except Exception as e:
    print(f"❌ Ошибка загрузки моделей: {e}")
    seg_model = None
    det_model = None


def sev_logit(area_ratio, alpha=18.0, beta=0.03):
    """Логистическая функция для расчета серьезности повреждения"""
    r = max(0.0, float(area_ratio))
    return 1.0 / (1.0 + math.exp(-alpha * (r - beta)))


def mask_area(mask_bool):
    """Площадь маски в пикселях"""
    return float(np.count_nonzero(mask_bool))


def dirtiness_score(img_bgr, car_mask_uint8):
    """Оценка загрязненности автомобиля"""
    if car_mask_uint8 is None or car_mask_uint8.sum() == 0:
        h, w = img_bgr.shape[:2]
        car_mask_uint8 = np.ones((h, w), np.uint8) * 255

    blur = cv2.bilateralFilter(img_bgr, 7, 75, 75)
    detail = cv2.absdiff(img_bgr, blur)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S, V = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    det_mag = detail.mean(axis=2).astype(np.float32)

    if det_mag.max() > 0:
        det_mag /= det_mag.max()

    dirty_map = 0.7 * det_mag + 0.3 * ((255 - S) / 255.0 * (255 - V) / 255.0)
    m = dirty_map[car_mask_uint8 > 0]

    if m.size < 50:
        return 0.0

    thr = np.quantile(m, 0.75)
    frac = float((m > thr).mean())
    return float(min(1.0, max(0.0, frac)))


def analyze_car_image(img_bgr):
    """Основная функция анализа изображения"""
    h, w = img_bgr.shape[:2]

    part_masks = {}
    car_mask = np.zeros((h, w), np.uint8)

    if seg_model:
        seg_res = seg_model(img_bgr, verbose=False)[0]
        part_names = seg_res.names

        if getattr(seg_res, "masks", None) is not None:
            for mi, m in enumerate(seg_res.masks.data):
                cls_id = int(seg_res.boxes.cls[mi].item())
                name = part_names.get(cls_id, str(cls_id))
                mask = (m.cpu().numpy() * 255).astype(np.uint8)
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

                if name in part_masks:
                    part_masks[name] = np.maximum(part_masks[name], mask)
                else:
                    part_masks[name] = mask

                if name != "background":
                    car_mask = np.maximum(car_mask, mask)

    if car_mask.sum() == 0:
        car_mask[:] = 255

    detections = []
    if det_model:
        det_res = det_model(img_bgr, conf=DET_CONF_THR, verbose=False)[0]
        det_names = det_res.names

        for b in det_res.boxes:
            cls = int(b.cls.item())
            name = det_names.get(cls, str(cls)).lower()
            conf = float(b.conf.item())
            x1, y1, x2, y2 = map(int, b.xyxy.cpu().numpy()[0])

            x1_norm = x1 / w
            y1_norm = y1 / h
            x2_norm = x2 / w
            y2_norm = y2 / h

            detections.append({
                "name": name,
                "confidence": conf,
                "bbox_absolute": [x1, y1, x2, y2],
                "bbox_normalized": [x1_norm, y1_norm, x2_norm, y2_norm],
                "bbox_width": x2 - x1,
                "bbox_height": y2 - y1
            })

    per_part = {}
    global_damage_acc = 0.0

    for detection in detections:
        name = detection["name"]
        conf = detection["confidence"]
        x1, y1, x2, y2 = detection["bbox_absolute"]

        box_mask = np.zeros((h, w), np.uint8)
        cv2.rectangle(box_mask, (max(0, x1), max(0, y1)), (min(w - 1, x2), min(h - 1, y2)), 255, -1)
        box_bool = box_mask > 0

        best_part, best_iou = None, 0.0
        for p_name, pmask in part_masks.items():
            if p_name == "background":
                continue
            pmask_bool = pmask > 0
            inter = mask_area(pmask_bool & box_bool)
            if inter == 0:
                continue
            u = mask_area(pmask_bool) + mask_area(box_bool) - inter
            iou = inter / (u + 1e-6)
            if iou > best_iou:
                best_iou, best_part = iou, p_name

        if best_part is None or best_iou < IOU_PART_ASSIGN_THR:
            best_part = "unknown"

        if best_part != "unknown":
            pmask_bool = (part_masks[best_part] > 0)
            part_area = mask_area(pmask_bool)
            inter_area = mask_area(pmask_bool & box_bool)
        else:
            car_bool = (car_mask > 0)
            part_area = mask_area(car_bool)
            inter_area = mask_area(car_bool & box_bool)

        ratio = inter_area / (part_area + 1e-6)
        sev0_1 = sev_logit(ratio)
        weight = DAMAGE_CLASS_WEIGHTS.get(name, 0.5)
        part_weight = PART_IMPORTANCE.get(best_part, 1.0)
        contrib = sev0_1 * weight * part_weight
        global_damage_acc += contrib

        detection_data = {
            "type": name,
            "confidence": conf,
            "severity": sev0_1,
            "severity_pct": int(round(sev0_1 * 100)),
            "bbox_absolute": [x1, y1, x2, y2],
            "bbox_normalized": detection["bbox_normalized"],
            "image_width": w,
            "image_height": h
        }

        per_part.setdefault(best_part, []).append(detection_data)

    part_summary = []
    for p, items in per_part.items():
        items.sort(key=lambda x: x["severity"], reverse=True)
        top = items[0]
        part_summary.append({
            "part": p,
            "main_issue": top["type"],
            "severity_pct": top["severity_pct"],
            "total_issues": len(items),
            "issues": items
        })

    part_summary.sort(key=lambda d: d["severity_pct"], reverse=True)

    damage_score = 1.0 - math.exp(-global_damage_acc)
    damage_pct = int(round(100 * max(0.0, min(1.0, damage_score))))
    dirt_pct = int(round(100 * max(0.0, min(1.0, dirtiness_score(img_bgr, car_mask)))))
    normal_pct = int(round(100 * max(0.0, 1.0 - max(damage_score, dirtiness_score(img_bgr, car_mask)))))

    return {
        "overall": {
            "dirty_pct": dirt_pct,
            "damaged_pct": damage_pct,
            "normal_pct": normal_pct,
            "total_defects": sum(len(items) for items in per_part.values()),
            "image_width": w,
            "image_height": h
        },
        "parts_analysis": part_summary,
        "detections_count": len(detections),
        "car_mask_area": int(mask_area(car_mask > 0))
    }


def create_visualization(img_bgr, analysis_result, part_masks, detections):
    """Создание визуализации с результатами"""
    canvas = img_bgr.copy()
    h, w = img_bgr.shape[:2]

    for p, pmask in part_masks.items():
        if p == "background":
            continue
        cnts, _ = cv2.findContours((pmask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, (120, 120, 120), 1)

    for detection in detections:
        name = detection["name"]
        conf = detection["confidence"]
        x1, y1, x2, y2 = detection["bbox_absolute"]

        color = (0, 140, 255)
        if 'scratch' in name.lower():
            color = (0, 255, 255)
        elif 'dent' in name.lower():
            color = (0, 0, 255)
        elif 'dirt' in name.lower():
            color = (255, 0, 0)

        if x1 and y1 and x2 and y2:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, f"{name} {conf:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.putText(canvas, f"dirty {analysis_result['overall']['dirty_pct']}%",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 200, 60), 2)
    cv2.putText(canvas, f"damaged {analysis_result['overall']['damaged_pct']}%",
                (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 50, 220), 2)
    cv2.putText(canvas, f"normal {analysis_result['overall']['normal_pct']}%",
                (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 50), 2)
    cv2.putText(canvas, f"defects: {analysis_result['overall']['total_defects']}",
                (10, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return canvas


@app.post("/upload")
async def upload_photo(
        photo: UploadFile = File(...),
        model_name: Optional[str] = Form(None),
        additionalInfo: Optional[str] = Form(None)
):
    try:
        create_directories()

        if not photo.content_type.startswith('image/'):
            response = {
                "error": "File is not an image"
            }
            logger.error(f"Invalid file type: {photo.filename}")
            return JSONResponse(status_code=400, content=response)

        image_data = await photo.read()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        original_filename = f"uploads/{timestamp}_{photo.filename}"

        with open(original_filename, "wb") as f:
            f.write(image_data)

        image = Image.open(io.BytesIO(image_data))
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        analysis_result = analyze_car_image(img_bgr)

        detections_for_viz = []
        for part_data in analysis_result.get("parts_analysis", []):
            for issue in part_data.get("issues", []):
                detections_for_viz.append({
                    "name": issue["type"],
                    "confidence": issue["confidence"],
                    "bbox_absolute": issue["bbox_absolute"]
                })

        processed_image = create_visualization(img_bgr, analysis_result, {}, detections_for_viz)

        processed_filename = f"processed/{timestamp}_processed_{photo.filename}"
        cv2.imwrite(processed_filename, processed_image)

        # Формируем ответ
        response = {
            "status": "success",
            "filename": photo.filename,
            "saved_original": original_filename,
            "saved_processed": processed_filename,
            "analysis": analysis_result,
            "overall_condition": "damaged" if analysis_result["overall"]["damaged_pct"] > 50 else "intact",
            "cleanliness": "clean" if analysis_result["overall"]["dirty_pct"] < 30 else "dirty",
            "model_used": model_name or "yolov8_advanced",
            "additional_info": additionalInfo or "",
            "processing_time": datetime.now().isoformat(),
            "is_fallback": seg_model is None or det_model is None
        }

        logger.info(f"Successful response for file {photo.filename}: {response}")
        return response

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        response = {
            "error": f"Internal server error: {str(e)}"
        }
        return JSONResponse(status_code=500, content=response)


@app.get("/image/{image_type}/{filename}")
async def get_image(image_type: str, filename: str):
    """Получение сохраненных изображений"""
    try:
        if image_type == "original":
            file_path = Path("uploads") / filename
        elif image_type == "processed":
            file_path = Path("processed") / filename
        else:
            return JSONResponse(status_code=400, content={"error": "Invalid image type"})

        if file_path.exists():
            return FileResponse(file_path)
        else:
            return JSONResponse(status_code=404, content={"error": "Image not found"})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "segmentation_model": seg_model is not None,
            "detection_model": det_model is not None
        },
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    create_directories()
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8085)