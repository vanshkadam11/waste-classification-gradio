import os
import cv2
import torch
import numpy as np
import logging
import gradio as gr
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Full waste type mapping (exactly as you provided)
WASTE_TYPE_MAP = {
    'person': ('Person', 'Not Waste', 'None'),
    'bicycle': ('Bicycle', 'Not Waste', 'None'),
    'car': ('Car', 'Not Waste', 'None'),
    'motorcycle': ('Motorcycle', 'Not Waste', 'None'),
    'airplane': ('Airplane', 'Not Waste', 'None'),
    'bus': ('Bus', 'Not Waste', 'None'),
    'train': ('Train', 'Not Waste', 'None'),
    'truck': ('Truck', 'Not Waste', 'None'),
    'boat': ('Boat', 'Not Waste', 'None'),
    'traffic light': ('Traffic Light', 'Not Waste', 'None'),
    'fire hydrant': ('Fire Hydrant', 'Not Waste', 'None'),
    'stop sign': ('Stop Sign', 'Dry', 'Blue Bin'),
    'parking meter': ('Parking Meter', 'Not Waste', 'None'),
    'bench': ('Bench', 'Not Waste', 'None'),
    'bird': ('Bird', 'Not Waste', 'None'),
    'cat': ('Cat', 'Not Waste', 'None'),
    'dog': ('Dog', 'Not Waste', 'None'),
    'horse': ('Horse', 'Not Waste', 'None'),
    'sheep': ('Sheep', 'Not Waste', 'None'),
    'cow': ('Cow', 'Not Waste', 'None'),
    'elephant': ('Elephant', 'Not Waste', 'None'),
    'bear': ('Bear', 'Not Waste', 'None'),
    'zebra': ('Zebra', 'Not Waste', 'None'),
    'giraffe': ('Giraffe', 'Not Waste', 'None'),
    'backpack': ('Backpack', 'Dry', 'Blue Bin'),
    'umbrella': ('Umbrella', 'Dry', 'Blue Bin'),
    'handbag': ('Handbag', 'Dry', 'Blue Bin'),
    'tie': ('Tie', 'Dry', 'Blue Bin'),
    'suitcase': ('Suitcase', 'Dry', 'Blue Bin'),
    'frisbee': ('Frisbee', 'Dry', 'Blue Bin'),
    'skis': ('Skis', 'Dry', 'Blue Bin'),
    'snowboard': ('Snowboard', 'Dry', 'Blue Bin'),
    'sports ball': ('Sports Ball', 'Dry', 'Blue Bin'),
    'kite': ('Kite', 'Dry', 'Blue Bin'),
    'baseball bat': ('Baseball Bat', 'Dry', 'Blue Bin'),
    'baseball glove': ('Baseball Glove', 'Dry', 'Blue Bin'),
    'skateboard': ('Skateboard', 'Dry', 'Blue Bin'),
    'surfboard': ('Surfboard', 'Dry', 'Blue Bin'),
    'tennis racket': ('Tennis Racket', 'Dry', 'Blue Bin'),
    'bottle': ('Plastic Bottle', 'Dry', 'Blue Bin'),
    'wine glass': ('Wine Glass', 'Dry', 'Blue Bin'),
    'cup': ('Plastic Cup', 'Dry', 'Blue Bin'),
    'fork': ('Fork', 'Dry', 'Blue Bin'),
    'knife': ('Knife', 'Dry', 'Blue Bin'),
    'spoon': ('Spoon', 'Dry', 'Blue Bin'),
    'bowl': ('Bowl', 'Dry', 'Blue Bin'),
    'banana': ('Banana', 'Wet', 'Green Bin'),
    'apple': ('Apple', 'Wet', 'Green Bin'),
    'sandwich': ('Sandwich', 'Wet', 'Green Bin'),
    'orange': ('Orange', 'Wet', 'Green Bin'),
    'broccoli': ('Broccoli', 'Wet', 'Green Bin'),
    'carrot': ('Carrot', 'Wet', 'Green Bin'),
    'hot dog': ('Hot Dog', 'Wet', 'Green Bin'),
    'pizza': ('Pizza', 'Wet', 'Green Bin'),
    'donut': ('Donut', 'Wet', 'Green Bin'),
    'cake': ('Cake', 'Wet', 'Green Bin'),
    'chair': ('Chair', 'Not Waste', 'None'),
    'couch': ('Couch', 'Not Waste', 'None'),
    'potted plant': ('Potted Plant', 'Wet', 'Green Bin'),
    'bed': ('Bed', 'Not Waste', 'None'),
    'dining table': ('Dining Table', 'Not Waste', 'None'),
    'toilet': ('Toilet', 'Not Waste', 'None'),
    'tv': ('TV', 'Hazardous', 'Red Bin'),
    'laptop': ('Laptop', 'Hazardous', 'Red Bin'),
    'mouse': ('Computer Mouse', 'Hazardous', 'Red Bin'),
    'remote': ('Remote', 'Hazardous', 'Red Bin'),
    'keyboard': ('Keyboard', 'Hazardous', 'Red Bin'),
    'cell phone': ('Cell Phone', 'Hazardous', 'Red Bin'),
    'microwave': ('Microwave', 'Hazardous', 'Red Bin'),
    'oven': ('Oven', 'Not Waste', 'None'),
    'toaster': ('Toaster', 'Hazardous', 'Red Bin'),
    'sink': ('Sink', 'Not Waste', 'None'),
    'refrigerator': ('Refrigerator', 'Not Waste', 'None'),
    'book': ('Book', 'Dry', 'Blue Bin'),
    'clock': ('Clock', 'Hazardous', 'Red Bin'),
    'vase': ('Vase', 'Dry', 'Blue Bin'),
    'scissors': ('Scissors', 'Dry', 'Blue Bin'),
    'teddy bear': ('Teddy Bear', 'Dry', 'Blue Bin'),
    'hair drier': ('Hair Drier', 'Hazardous', 'Red Bin'),
    'toothbrush': ('Toothbrush', 'Dry', 'Blue Bin')
}

# Global model
model = None

def load_yolo_model():
    global model
    try:
        model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True, trust_repo=True)
        model.conf = 0.5
        model.iou = 0.45
        logger.info("YOLOv5s model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load YOLOv5s: {e}")
        model = None

def detect_and_classify(frame):
    if model is None or frame is None:
        return []
    try:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model(frame_rgb, size=640)  # Better accuracy with 640
        detections = results.xyxy[0].cpu().numpy()
        
        output = []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            class_name = model.names[int(cls)]
            if class_name in WASTE_TYPE_MAP and conf > 0.5:
                waste_name, waste_type, disposal = WASTE_TYPE_MAP[class_name]
                if waste_type != 'Not Waste':
                    box = (int(x1), int(y1), int(x2), int(y2))
                    output.append((waste_name, waste_type, disposal, conf, box))
        return output
    except Exception as e:
        logger.error(f"Detection error: {e}")
        return []

def draw_bounding_box(frame, waste_name, waste_type, disposal, confidence, box_coords):
    x1, y1, x2, y2 = box_coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    label = f"{waste_name} ({waste_type}): {disposal} ({confidence:.2f})"
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 255, 0), -1)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return frame

def process_frame(img_pil):
    if img_pil is None:
        return img_pil
    
    # Convert PIL to OpenCV format
    frame = np.array(img_pil)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    
    detections = detect_and_classify(frame)
    
    for waste_name, waste_type, disposal, conf, box in detections:
        frame = draw_bounding_box(frame, waste_name, waste_type, disposal, conf, box)
    
    # Convert back to PIL for Gradio
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame)

# Load model at startup
logger.info("Loading YOLOv5s model...")
load_yolo_model()

# Clean dark full-screen interface
css = """
body, html { margin: 0; padding: 0; background: black; }
.gradio-container { max-width: 100% !important; margin: 0 !important; padding: 1rem; background: black; }
footer { display: none !important; }
h1 { color: white; text-align: center; margin: 10px 0; }
p { color: #aaa; text-align: center; }
"""

js = """() => {
    if (!window.location.search.includes('__theme=dark')) {
        window.location.search = '__theme=dark';
    }
}"""

with gr.Blocks(css=css, js=js, title="Waste Classifier") as demo:
    gr.HTML("<h1>🗑️ Real-Time Waste Detector</h1>")
    gr.Markdown("<p>Point camera at waste • Only recyclable/compostable/hazardous items are highlighted</p>")
    
    camera = gr.Image(
        sources=["webcam"],
        streaming=True,
        type="pil",
        label="",
        height=640,
        width="100%",
        show_label=False
    )
    
    camera.stream(
        fn=process_frame,
        inputs=camera,
        outputs=camera,
        time_limit=999999,
        stream_every=0.1
    )

# Required for Render.com deployment
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue(max_size=20).launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )
