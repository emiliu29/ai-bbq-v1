from ultralytics import YOLO


model = YOLO('yolov8n.pt') 


results = model.train(
    data='meat.yaml', 
    epochs=7, 
    imgsz=640, 
    device='mps',       # 如果是 Mac 沒 GPU 請改為 'cpu'
    project='meat_project',
    name='v1_doneness'
)


metrics = model.val()

print("訓練完成！你的模型儲存在：meat_project/v1_doneness/weights/best.pt")