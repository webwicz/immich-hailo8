from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import ORJSONResponse
import orjson
import json
import numpy as np
import cv2
from PIL import Image
import io
import os
import base64
import contextlib
import asyncio

from hailo_platform.pyhailort.pyhailort import VDevice, FormatType

hailo_lock = asyncio.Lock()
hailo_stack = None
vdevice = None

scrfd_infer = None
scrfd_conf = None

arcface_infer = None
arcface_conf = None

clip_infer = None
clip_conf = None

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    global hailo_stack, vdevice
    global scrfd_infer, scrfd_conf
    global arcface_infer, arcface_conf
    global clip_infer, clip_conf
    
    hailo_stack = contextlib.ExitStack()
    try:
        vdevice = hailo_stack.enter_context(VDevice())
        
        scrfd_infer = vdevice.create_infer_model("models/face_detection.hef")
        for out in scrfd_infer.outputs: out.set_format_type(FormatType.FLOAT32)
        scrfd_conf = hailo_stack.enter_context(scrfd_infer.configure())
        
        arcface_infer = vdevice.create_infer_model("models/face_embedding.hef")
        for out in arcface_infer.outputs: out.set_format_type(FormatType.FLOAT32)
        arcface_conf = hailo_stack.enter_context(arcface_infer.configure())
        
        # Load CLIP if available for Smart Search
        if os.path.exists("models/clip.hef"):
            clip_infer = vdevice.create_infer_model("models/clip.hef")
            for out in clip_infer.outputs: out.set_format_type(FormatType.FLOAT32)
            clip_conf = hailo_stack.enter_context(clip_infer.configure())
        
        yield
    finally:
        hailo_stack.close()

app = FastAPI(lifespan=lifespan)

def run_face_detection(image: Image.Image, config: dict) -> list:
    # Preprocess
    input_shape = scrfd_infer.input(scrfd_infer.input_names[0]).shape
    img_np = np.array(image.convert('RGB'))
    input_h, input_w = input_shape[0], input_shape[1] # 640x640
    
    scale_w = img_np.shape[1] / input_w
    scale_h = img_np.shape[0] / input_h
    
    img_resized = cv2.resize(img_np, (input_w, input_h))
    img_bgr = cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)
    input_data = np.expand_dims(img_bgr, axis=0).astype(np.uint8)
    
    # Run Inference
    out_bufs = {name: np.empty(scrfd_infer.output(name).shape, dtype=np.float32) for name in scrfd_infer.output_names}
    bindings = scrfd_conf.create_bindings({scrfd_infer.input_names[0]: input_data}, out_bufs)
    scrfd_conf.run([bindings], 1000)
    
    # Postprocess exactly utilizing the named outputs
    # Stride 8: conv41 (score), conv42 (bbox)
    # Stride 16: conv49 (score), conv50 (bbox)
    # Stride 32: conv56 (score), conv57 (bbox)
    
    strides = [8, 16, 32]
    score_names = ['scrfd_10g/conv41', 'scrfd_10g/conv49', 'scrfd_10g/conv56']
    bbox_names = ['scrfd_10g/conv42', 'scrfd_10g/conv50', 'scrfd_10g/conv57']
    
    min_score = config.get("options", {}).get("minScore", 0.5)
    detections = []
    
    for level in range(3):
        score = out_bufs[score_names[level]] # (H, W, 2)
        bbox = out_bufs[bbox_names[level]]   # (H, W, 8)
        
        h, w = score.shape[:2]
        stride = strides[level]
        
        for y in range(h):
            for x in range(w):
                # 2 anchors per location
                for anchor in range(2):
                    score_val = score[y, x, anchor]
                    if score_val > min_score:
                        cx = (x * stride)
                        cy = (y * stride)
                        
                        dx = bbox[y, x, anchor * 4 + 0] * stride
                        dy = bbox[y, x, anchor * 4 + 1] * stride
                        dw = bbox[y, x, anchor * 4 + 2] * stride
                        dh = bbox[y, x, anchor * 4 + 3] * stride
                        
                        x1 = (cx - dx) * scale_w
                        y1 = (cy - dy) * scale_h
                        x2 = (cx + dw) * scale_w
                        y2 = (cy + dh) * scale_h
                        
                        detections.append({
                            "boundingBox": {
                                "x1": max(0, int(x1)), 
                                "y1": max(0, int(y1)), 
                                "x2": min(img_np.shape[1], int(x2)), 
                                "y2": min(img_np.shape[0], int(y2))
                            },
                            "score": float(score_val)
                        })
                        
    detections = sorted(detections, key=lambda x: x['score'], reverse=True)[:50]
    return detections

def run_face_embedding(face_img: Image.Image, config: dict) -> str:
    input_shape = arcface_infer.input(arcface_infer.input_names[0]).shape
    input_h, input_w = input_shape[0], input_shape[1]
    
    face_np = np.array(face_img.convert('RGB').resize((input_w, input_h)))
    face_bgr = cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR)
    input_data = np.expand_dims(face_bgr, axis=0).astype(np.uint8)
    
    out_bufs = {name: np.empty(arcface_infer.output(name).shape, dtype=np.float32) for name in arcface_infer.output_names}
    bindings = arcface_conf.create_bindings({arcface_infer.input_names[0]: input_data}, out_bufs)
    arcface_conf.run([bindings], 1000)
    
    embedding = out_bufs[arcface_infer.output_names[0]].flatten()
    # Immich specific normalization requirement
    norm = np.linalg.norm(embedding)
    if norm > 0: embedding = embedding / norm
    
    return json.dumps(embedding.astype(np.float32).tolist())

def run_clip_embedding(image: Image.Image) -> list:
    if clip_infer is None or clip_conf is None:
        print("CLIP model not loaded.")
        return []
        
    input_shape = clip_infer.input(clip_infer.input_names[0]).shape
    input_h, input_w = input_shape[0], input_shape[1]
    
    img_np = np.array(image.convert('RGB').resize((input_w, input_h)))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR) # Hailo typical input is RGB/BGR depending on compile
    input_data = np.expand_dims(img_bgr, axis=0).astype(np.uint8)
    
    out_bufs = {name: np.empty(clip_infer.output(name).shape, dtype=np.float32) for name in clip_infer.output_names}
    bindings = clip_conf.create_bindings({clip_infer.input_names[0]: input_data}, out_bufs)
    clip_conf.run([bindings], 1000)
    
    embedding = out_bufs[clip_infer.output_names[0]].flatten()
    norm = np.linalg.norm(embedding)
    if norm > 0: embedding = embedding / norm
    
    # Needs to match Postgres pgvector expected type (a string for Node PG driver or array of floats)
    # Immich expects raw array for clip payload, unlike facial-recognition which we hacked as a string earlier, 
    # but let's test if we need to json.dump or standard array depending on node backend.
    return embedding.astype(np.float32).tolist()

def crop_face(image: Image.Image, bbox: dict) -> Image.Image:
    x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
    if x2 <= x1 or y2 <= y1:
        return image.resize((112, 112))
    return image.crop((x1, y1, x2, y2))

@app.post("/predict")
async def predict(entries: str = Form(...), image: UploadFile = File(...)):
    config = json.loads(entries)
    image_data = await image.read()
    img = Image.open(io.BytesIO(image_data))
    
    response = {"imageWidth": img.width, "imageHeight": img.height}
    if "facial-recognition" in config:
        detections = []
        async with hailo_lock:
            scrfd_conf.activate()
            try:
                detections = run_face_detection(img, config["facial-recognition"].get("detection", {}))
            finally:
                scrfd_conf.deactivate()

        if "recognition" in config.get("facial-recognition", {}) and detections:
            async with hailo_lock:
                arcface_conf.activate()
                try:
                    for det in detections:
                        face_img = crop_face(img, det["boundingBox"])
                        det["embedding"] = run_face_embedding(face_img, config["facial-recognition"]["recognition"])
                finally:
                    arcface_conf.deactivate()

        response["facial-recognition"] = detections

    if "clip" in config:
        if clip_infer is not None:
            async with hailo_lock:
                clip_conf.activate()
                try:
                    embedding = run_clip_embedding(img)
                finally:
                    clip_conf.deactivate()
            response["clip"] = json.dumps(embedding) if embedding else None
        else:
            # Gracefully fail or return None if user hasn't downloaded the HEF
            response["clip"] = None
        
    return ORJSONResponse(response)
