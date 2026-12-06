# Number 4 output
```bash
uv run object_detection.py 
```

```
image 1/1 /home/erik-csuf/Documents/applied-ai-homework/hw5/vision_cpsc254/datasets/objects/objects.jpg: 448x640 1 person, 2 cats, 1 dog, 1 bed, 50.6ms
Speed: 1.9ms preprocess, 50.6ms inference, 1.4ms postprocess per image at shape (1, 3, 448, 640)
Results saved to /home/erik-csuf/Documents/applied-ai-homework/runs/detect/predict-2
Ground-truth object names: ['cat', 'person', 'dog']
Predicted box: name='dog', xyxy=[328.83, 100.88, 557.54, 332.35]
Predicted box: name='bed', xyxy=[7.63, 1.18, 599.91, 400.0]
Predicted box: name='cat', xyxy=[28.97, 78.15, 323.67, 396.49]
Predicted box: name='person', xyxy=[56.08, 19.26, 582.12, 399.42]
Predicted box: name='cat', xyxy=[57.55, 77.36, 320.91, 256.48]
Predicted object names: ['dog', 'bed', 'cat', 'person', 'cat']
```
