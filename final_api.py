import fastapi
import torch
from fastapi import UploadFile, FastAPI
from fastapi import Response
import io
from io import BytesIO
from PIL import Image
import os

app = FastAPI()

model = torch.hub.load('ultralytics/yolov5', 'custom', path='C:/Users/User/Desktop/inmind_internship/Final_task/yolov5/runs/train/exp3/weights/best.pt')

@app.get("/")
def show_index():
    return {"Message": "Welcome! Head to /docs for API usage"}
    
@app.post("/model_listing")
def list_models():
    return ["Model1", "Modle2", "Model3"]

@app.post("/JSON_inference")
async def JSON_inference(input_image: UploadFile):
    image_bytes = await input_image.read()
    image = Image.open(BytesIO(image_bytes))
    image = image.resize((640, 640))
    results = model(image)
    detections_tensor = results.xyxy[0]
    detection_info_list = []

    for detection in detections_tensor:
        x1 = int(detection[0])
        x2 = int(detection[1])
        y1 = int(detection[2])
        y2 = int(detection[3])
        confidence = float(detection[4])
        class_id = int(detection[5])
        detection_info = {"bbox:":[x1, x2, y1, y2], "confidence":confidence, "class_id":class_id}
        detection_info_list.append(detection_info)
        
        return {"Detections":detection_info_list}

@app.post("/image_inference")
async def image_inference(input_image: UploadFile):
    image_bytes = await input_image.read()
    image = Image.open(BytesIO(image_bytes))
    image = image.resize((640, 640))

    results = model(image)
    results.render()

    rendered_image = Image.fromarray(results.ims[0])

    buffer = io.BytesIO()

    rendered_image.save(buffer, format="PNG")
    buffer.seek(0)

    return Response(content=buffer.getvalue(), media_type="image/png")