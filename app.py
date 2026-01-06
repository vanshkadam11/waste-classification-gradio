import cv2
import torch
import numpy as np
import logging
import gradio as gr
from PIL import Image
import ngrok  # pip install ngrok

# ------------------ YOUR AUTHTOKEN ------------------
# Get it from: https://dashboard.ngrok.com/get-started/your-authtoken
NGROK_AUTHTOKEN = "33xxexsymaGWqjPUBCFfbP9Vv1J_4Jnu5AsEhGqv8xkgu4gm7"   # ← Replace this!

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Full waste type mapping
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

def load_yolo_model(model_name='yolov5n'):
    global model
    try:
        model = torch.hub.load('ultralytics/yolov5', model_name, pretrained=True, trust_repo=True)
        model.conf = 0.5
        model.iou = 0.45
        logger.info("YOLOv5 model %s loaded successfully", model_name)
    except Exception as e:
        logger.error(f"Failed to load YOLOv5 model: {e}")

def detect_and_classify(frame):
    if model is None:
        return []
    try:
        results = model(frame, size=320)
        detections = results.xyxy[0].cpu().numpy()
        output = []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            class_name = model.names[int(cls)].lower()
            if class_name in WASTE_TYPE_MAP and conf > 0.5:
                waste_name, waste_type, disposal = WASTE_TYPE_MAP[class_name]
                if waste_type != 'Not Waste':
                    output.append((waste_name, waste_type, disposal, conf,
                                   (int(x1), int(y1), int(x2), int(y2))))
        return output
    except Exception as e:
        logger.error(f"Detection error: {e}")
        return []

def draw_bounding_box(frame, waste_name, waste_type, disposal, confidence, box_coords):
    x1, y1, x2, y2 = box_coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label = f"{waste_name} ({waste_type}): {disposal} ({confidence:.2f})"
    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def process_frame(frame):
    if model is None or frame is None:
        return frame
    if isinstance(frame, Image.Image):
        frame = np.array(frame)
    annotated = frame.copy()
    detections = detect_and_classify(frame)
    for waste_name, waste_type, disposal, conf, box in detections:
        annotated = draw_bounding_box(annotated, waste_name, waste_type, disposal, conf, box)
    return annotated

# Load model
logger.info("Loading YOLOv5 model...")
load_yolo_model('yolov5n')

# Clean, minimal CSS
style_html = """
<style>
    body, html { height: 100%; margin: 0; padding: 0; }
    .gradio-container { max-width: 100% !important; margin: 0 !important; padding: 0 !important; background: black; }
    footer { display: none !important; }
</style>
"""

with gr.Blocks() as demo:
    gr.HTML(style_html)
    gr.Markdown("<h1 style='text-align:center; color:white; margin:10px;'>🗑️ Waste Detector</h1>")
    camera = gr.Image(
        sources=["webcam"],
        streaming=True,
        type="pil",
        label="",
        show_label=False,
        interactive=True,
        container=True 
    )

    camera.stream(
        fn=process_frame,
        inputs=camera,
        outputs=camera,
        stream_every=0.1
    )

# Start ngrok tunnel
if NGROK_AUTHTOKEN == "33xxexsymaGWqjPUBCFfbP9Vv1J_4Jnu5AsEhGqv8xkgu4gm7":
    print("ERROR: Please replace 'YOUR_NGROK_AUTHTOKEN_HERE' with your real ngrok authtoken!")
else:
    ngrok.set_auth_token(NGROK_AUTHTOKEN)
    listener = ngrok.forward(7860, domain="your-stable-domain.ngrok-free.app")  # optional: use reserved domain
    logger.info(f"Public URL (open this in browser/phone): {listener.url()}")

# Launch the app
demo.queue(max_size=20).launch(
    server_name="0.0.0.0",
    server_port=7860,
    share=True  # we use ngrok instead
)