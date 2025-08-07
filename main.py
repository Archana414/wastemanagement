from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import tensorflow as tf
import uvicorn

# Load your trained model
model = tf.keras.models.load_model("waste_classifier_model.h5")
IMZ_SIZE = 128  # Consistent with your training

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'plastic']  # Update as per your actual labels

app = FastAPI(title="Waste Classification API")

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file).convert("RGB")
        image = image.resize((IMZ_SIZE, IMZ_SIZE))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        predicted_class = CLASS_NAMES[np.argmax(predictions)]
        confidence = float(np.max(predictions))

        return JSONResponse({
            "predicted_class": predicted_class,
            "confidence": confidence
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# Optional: Run the server directly for local testing
# if _name_ == "_main_":
#     uvicorn.run(app, host="0.0.0.0", port=8000)